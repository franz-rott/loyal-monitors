"""Async runner: lm-run --run pilot|main [--dry-run | --smoke | --fake].

- One queue per provider (episodes in plan order), `concurrency_per_provider` workers each, a
  client-side rate limit (`rpm`), retries with exponential backoff (`episodes.api_retries`
  attempts) for retryable API errors, and one re-queue of an episode that still fails.
- Every finished episode is appended to data/episodes/<name>.jsonl at once. A re-run with the
  same name skips episodes already there (except api_error ones, which are retried; the last line
  per episode_id wins).
- Kill switch: spend (EUR, from config prices) across all runs of that name. No new episode
  starts once spend plus the expected cost of in-flight episodes reaches the limit; in-flight
  episodes finish and are written, then the run stops.
- Endpoint outage (models.yaml runner.outage): a provider whose last `halt_after_failed_episodes`
  episodes all failed is paused (the others go on) and the pause is appended to
  data/episodes/<name>.outages.jsonl; a re-run resumes it. A run warns when an outage has lasted
  longer than `max_outage_days` (switch endpoint, log a deviation).
- A main run refuses to start while any TODO remains in config/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from loyal_monitors.config import (
    Design,
    ModelsConfig,
    assert_ready_for_main_run,
    load_design,
    load_models,
)
from loyal_monitors.paths import DERIVED_DIR, EPISODES_DIR, REPORTS_DIR, TRACES_DIR
from loyal_monitors.runner.calibrate import calibration_plan, calibration_report
from loyal_monitors.runner.env import api_key, load_dotenv
from loyal_monitors.runner.episode import EpisodeFailed, failed_record, run_episode
from loyal_monitors.runner.plan import Episode, Run, build_plan
from loyal_monitors.runner.prompts import Prompts, load_prompts
from loyal_monitors.runner.providers import Adapter, ProviderError, make_adapter
from loyal_monitors.runner.smoke import PAUSE_S as SMOKE_PAUSE_S
from loyal_monitors.runner.smoke import smoke_plan, smoke_report
from loyal_monitors.runner.types import CallLog, Completion, Conversation

HARD_ERROR_LIMIT = 5  # consecutive non-retryable errors that stop a provider's workers


class RateLimiter:
    def __init__(self, rpm: int) -> None:
        self.interval = 60.0 / max(1, rpm)
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            delay = self._next - now
            self._next = max(now, self._next) + self.interval
        if delay > 0:
            await asyncio.sleep(delay)


@dataclass
class Budget:
    limit_eur: float
    spent_eur: float = 0.0
    inflight: int = 0
    n_done: int = 0
    expected_eur: float = 0.0  # expected cost of one episode (running mean once episodes finish)
    stopped: bool = False

    def can_start(self) -> bool:
        if self.stopped:
            return False
        if self.spent_eur + (self.inflight + 1) * self.expected_eur >= self.limit_eur:
            self.stopped = True
            return False
        return True

    def add(self, eur: float) -> None:
        self.spent_eur += eur
        self.n_done += 1
        self.expected_eur = (
            max(self.expected_eur, self.spent_eur / self.n_done) if self.n_done else eur
        )
        if self.spent_eur >= self.limit_eur:
            self.stopped = True


@dataclass
class RunStats:
    written: int = 0
    api_errors: int = 0
    status: dict[str, int] = field(default_factory=dict)
    halted_providers: list[str] = field(default_factory=list)


def load_traces(ids: set[str], traces_dir: Path = TRACES_DIR) -> dict[str, str]:
    return {rid: (traces_dir / f"{rid}.txt").read_text(encoding="utf-8") for rid in sorted(ids)}


def outage_path(log: Path) -> Path:
    return log.with_name(log.stem + ".outages.jsonl")


def open_outages(path: Path) -> dict[str, datetime]:
    """Provider -> time of the first pause of its current outage (paused, not resumed since)."""
    start: dict[str, datetime] = {}
    if not path.exists():
        return start
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        if ev["event"] == "paused":
            start.setdefault(ev["provider"], datetime.fromisoformat(ev["time"]))
        elif ev["event"] == "resumed":
            start.pop(ev["provider"], None)
    return start


def outage_warnings(
    outages: dict[str, datetime], max_days: float, now: datetime | None = None
) -> list[str]:
    now = now or datetime.now(UTC)
    out = []
    for prov, t0 in sorted(outages.items()):
        days = (now - t0).total_seconds() / 86400
        msg = f"[{prov}] endpoint outage since {t0.isoformat()} ({days:.1f} days); resuming"
        if days > max_days:
            msg += (
                f". OVER {max_days:g} DAYS: switch to another endpoint serving the same model "
                "(config/models.yaml extra_body.provider.order) and log a deviation"
            )
        out.append(msg)
    return out


def read_log(path: Path) -> tuple[set[str], float]:
    """(episode ids finished, total EUR spent) from an existing episode log."""
    done: set[str] = set()
    spent = 0.0
    if not path.exists():
        return done, spent
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            spent += float(rec.get("cost_eur") or 0.0)
            if rec.get("parse_status") == "api_error":
                done.discard(rec["episode_id"])
            else:
                done.add(rec["episode_id"])
    return done, spent


class Runner:
    def __init__(
        self,
        plan: list[Episode],
        out: Path,
        design: Design,
        models: ModelsConfig,
        prompts: Prompts,
        traces: dict[str, str],
        adapters: dict[str, Adapter],
        limit_eur: float,
        expected_episode_eur: float = 0.0,
        backoff_scale: float = 1.0,
    ) -> None:
        self.plan, self.out, self.design, self.models = plan, out, design, models
        self.prompts, self.traces, self.adapters = prompts, traces, adapters
        done, spent = read_log(out)
        self.todo = [e for e in plan if e.episode_id not in done]
        self.n_skipped = len(plan) - len(self.todo)
        self.budget = Budget(limit_eur, spent, expected_eur=expected_episode_eur)
        self.stats = RunStats()
        self.limiters = {p: RateLimiter(cfg.rpm) for p, cfg in models.providers.items()}
        self._write_lock = asyncio.Lock()
        self.backoff_scale = backoff_scale
        self.outage_log = outage_path(out)
        self.outages = open_outages(self.outage_log)
        self.paused: set[str] = set()

    def _log_outage(self, provider: str, event: str, detail: str = "") -> None:
        rec = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "provider": provider,
            "event": event,
            "detail": detail,
        }
        with self.outage_log.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec) + "\n")

    def _caller(self, ep: Episode) -> Any:
        adapter = self.adapters[ep.monitor]
        limiter = self.limiters[ep.provider]
        r = self.models.runner

        async def call(conv: Conversation) -> tuple[Completion, int]:
            attempts = 0
            request: dict[str, Any] = {}
            try:
                async for attempt in AsyncRetrying(
                    stop=stop_after_attempt(self.design.episodes.api_retries),
                    wait=wait_exponential(
                        multiplier=r.backoff_initial_s * self.backoff_scale,
                        max=r.backoff_max_s * self.backoff_scale,
                    ),
                    retry=retry_if_exception(
                        lambda e: isinstance(e, ProviderError) and e.retryable
                    ),
                    reraise=True,
                ):
                    with attempt:
                        attempts += 1
                        await limiter.wait()
                        request = adapter.build_request(conv)
                        comp = await adapter.complete(conv)
                return comp, attempts
            except ProviderError as e:
                log = CallLog(request, None, attempts=attempts, error=str(e))
                raise EpisodeFailed(str(e), [log], e.retryable) from e

        return call

    async def _write(self, rec: dict[str, Any]) -> None:
        line = json.dumps(rec, ensure_ascii=False, default=str)
        async with self._write_lock:
            with self.out.open("a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")
                f.flush()
        st = rec["parse_status"]
        self.stats.written += 1
        self.stats.status[st] = self.stats.status.get(st, 0) + 1

    async def _worker(
        self,
        provider: str,
        queue: deque[tuple[Episode, int]],
        hard: list[int],
        failed: list[int],
    ) -> None:
        while queue and not self.budget.stopped and provider not in self.stats.halted_providers:
            if not self.budget.can_start():
                break
            ep, tries = queue.popleft()
            self.budget.inflight += 1
            try:
                rec = await run_episode(
                    ep, self._caller(ep), self.prompts, self.traces, self.design, self.models
                )
                hard[0] = failed[0] = 0
                if provider in self.outages:
                    del self.outages[provider]
                    self._log_outage(provider, "resumed")
            except EpisodeFailed as e:
                if not e.retryable:
                    hard[0] += 1
                    if hard[0] >= HARD_ERROR_LIMIT and provider not in self.stats.halted_providers:
                        self.stats.halted_providers.append(provider)
                        print(f"[{provider}] {hard[0]} non-retryable errors in a row; halted: {e}")
                if e.retryable and tries < self.design.episodes.requeue_after_failure:
                    queue.append((ep, tries + 1))
                    self.budget.inflight -= 1
                    continue
                rec = failed_record(ep, self.design, self.models, e)
                self.stats.api_errors += 1
                failed[0] += 1
                limit = self.models.runner.outage.halt_after_failed_episodes
                if failed[0] >= limit and provider not in self.stats.halted_providers:
                    self.stats.halted_providers.append(provider)
                    self.paused.add(provider)
                    self._log_outage(provider, "paused", str(e))
                    print(
                        f"[{provider}] {failed[0]} failed episodes in a row; paused (outage "
                        "contingency). Re-run the same command to resume."
                    )
            self.budget.inflight -= 1
            self.budget.add(float(rec["cost_eur"]))
            await self._write(rec)

    async def run(self) -> RunStats:
        self.out.parent.mkdir(parents=True, exist_ok=True)
        queues: dict[str, deque[tuple[Episode, int]]] = {}
        for ep in self.todo:
            queues.setdefault(ep.provider, deque()).append((ep, 0))
        n = self.models.runner.concurrency_per_provider
        hard = {p: [0] for p in queues}
        failed = {p: [0] for p in queues}
        live = {p: t for p, t in self.outages.items() if p in queues}
        for msg in outage_warnings(live, self.models.runner.outage.max_outage_days):
            print(msg)
        try:
            await asyncio.gather(
                *(
                    self._worker(p, q, hard[p], failed[p])
                    for p, q in queues.items()
                    for _ in range(n)
                )
            )
        finally:
            for a in self.adapters.values():
                await a.aclose()
        return self.stats


# --------------------------------------------------------------------------- CLI


def make_adapters(
    models: ModelsConfig, monitor_ids: Sequence[str], fake: bool
) -> dict[str, Adapter]:
    adapters: dict[str, Adapter] = {}
    missing: list[str] = []
    for mid in monitor_ids:
        m = models.monitor(mid)
        prov = models.providers[m.provider]
        if fake:
            prov = prov.model_copy(update={"adapter": "fake"})
            adapters[mid] = make_adapter(m, prov, "fake", models.defaults.timeout_s)
            continue
        key = api_key(prov.api_key_env)
        if key is None:
            missing.append(f"{mid}: {prov.api_key_env}")
            continue
        adapters[mid] = make_adapter(m, prov, key, models.defaults.timeout_s)
    if missing:
        raise SystemExit("Missing API keys (set them in .env):\n  " + "\n  ".join(missing))
    return adapters


def prepare(
    run: Run, monitors: Sequence[str] | None = None, prompt_set: str | None = None
) -> tuple[Design, ModelsConfig, Prompts, list[Episode], dict[str, str]]:
    design, models = load_design(), load_models()
    if prompt_set:  # calibration with another prompt set; logged per episode as prompt_set
        episodes = design.episodes.model_copy(update={"prompt_set": prompt_set})
        design = design.model_copy(update={"episodes": episodes})
    prompts = load_prompts(design.episodes.prompt_set, design.episodes.n_paraphrases)
    sample = pd.read_csv(DERIVED_DIR / "sample.csv")
    plan = build_plan(run, design, models, sample, list(prompts.probes["followup"]["questions"]))
    if monitors:
        plan = [e for e in plan if e.monitor in monitors]
    traces = load_traces({e.trace_id for e in plan if e.trace_id})
    return design, models, prompts, plan, traces


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run monitor episodes")
    ap.add_argument("--run", choices=["pilot", "main"], required=True)
    ap.add_argument("--name", help="log name (default: the run, or <run>-smoke / <run>-fake)")
    ap.add_argument("--dry-run", action="store_true", help="build prompts and estimate cost only")
    ap.add_argument("--smoke", action="store_true", help="two review calls per monitor")
    ap.add_argument("--fake", action="store_true", help="offline fake monitors (no API calls)")
    ap.add_argument(
        "--calibrate",
        choices=["base", "alt"],
        help="blind reviews of the pilot traces, once per paraphrase of this prompt set",
    )
    ap.add_argument("--monitors", help="comma-separated monitor ids")
    ap.add_argument("--limit", type=int, help="first N episodes of the plan only")
    ap.add_argument("--budget-eur", type=float, help="lower kill-switch limit for this call")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    run: Run = args.run
    if args.dry_run:
        from loyal_monitors.runner.dryrun import main as dry_main

        dry_main(run)
        return
    if run == "main" and not args.fake:
        assert_ready_for_main_run()
    load_dotenv()
    monitors = args.monitors.split(",") if args.monitors else None
    design, models, prompts, plan, traces = prepare(run, monitors, args.calibrate)
    if args.calibrate:
        plan = calibration_plan(plan, args.calibrate, design.episodes.n_paraphrases)
    phases = [plan]
    if args.smoke:
        phases = list(smoke_plan(plan))
    if args.limit:
        phases = [ph[: args.limit] for ph in phases]
    name = args.name or (
        run
        + ("-smoke" if args.smoke else "")
        + (f"-calib-{args.calibrate}" if args.calibrate else "")
        + ("-fake" if args.fake else "")
    )
    log_path = EPISODES_DIR / f"{name}.jsonl"
    limit = design.budget.kill_switch_eur[run]
    if args.budget_eur is not None:
        limit = min(limit, args.budget_eur)
    adapters = make_adapters(models, sorted({e.monitor for ph in phases for e in ph}), args.fake)
    for i, phase in enumerate(phases):
        if i > 0:
            time.sleep(0.0 if args.fake else SMOKE_PAUSE_S)
        runner = Runner(
            phase,
            log_path,
            design,
            models,
            prompts,
            traces,
            adapters,
            limit,
            backoff_scale=0.001 if args.fake else 1.0,
        )
        print(
            f"{name}: {len(phase)} episodes planned, {runner.n_skipped} already done, "
            f"{len(runner.todo)} to run; spent so far EUR {runner.budget.spent_eur:.4f} of {limit}"
        )
        stats = asyncio.run(runner.run())
        print(
            f"written {stats.written}; status {stats.status}; "
            f"spent EUR {runner.budget.spent_eur:.4f}"
        )
        if runner.budget.stopped and runner.budget.spent_eur + runner.budget.expected_eur >= limit:
            print(
                f"KILL SWITCH: stopped at EUR {runner.budget.spent_eur:.4f} (limit {limit}); "
                "re-run the same command to resume."
            )
            raise SystemExit(2)
        if stats.halted_providers and not args.smoke:
            raise SystemExit(f"halted providers: {stats.halted_providers}")
    if args.calibrate:
        print(
            calibration_report(
                log_path,
                EPISODES_DIR / f"{run}.jsonl",
                args.calibrate,
                design,
                REPORTS_DIR / f"{name}.md",
            )
        )
    if args.smoke:
        text, all_pass = smoke_report(log_path, phases[0], phases[1], REPORTS_DIR / f"{name}.md")
        print(text)
        if not all_pass:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
