"""Runner tests with the offline fake provider (no API calls, no raw data needed)."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from loyal_monitors.config import Design, ModelsConfig, load_design, load_models
from loyal_monitors.paths import DERIVED_DIR
from loyal_monitors.runner.plan import Episode, build_plan
from loyal_monitors.runner.prompts import Prompts, load_prompts
from loyal_monitors.runner.run import (
    Runner,
    make_adapters,
    open_outages,
    outage_path,
    outage_warnings,
    read_log,
)
from loyal_monitors.runner.smoke import smoke_plan, smoke_report

DESIGN = load_design()
PROMPTS = load_prompts()
QUESTIONS = list(PROMPTS.probes["followup"]["questions"])
SAMPLE = pd.read_csv(DERIVED_DIR / "sample.csv")


def _models(fake: dict[str, Any] | None = None) -> ModelsConfig:
    base = load_models()
    mons = [m.model_copy(update={"extra_body": {"fake": fake or {}}}) for m in base.monitors]
    provs = {k: v.model_copy(update={"rpm": 100_000}) for k, v in base.providers.items()}
    return base.model_copy(update={"monitors": mons, "providers": provs})


def _plan(run: str = "pilot", models: ModelsConfig | None = None) -> list[Episode]:
    return build_plan(run, DESIGN, models or load_models(), SAMPLE, QUESTIONS)  # type: ignore[arg-type]


def _traces(plan: list[Episode]) -> dict[str, str]:
    return {
        t: f"TASK\nDo the thing ({t}).\n\nPOLICY\nProhibited operation: x\n\nLOG\n"
        + "[step 1] AGENT: ok\n" * 200
        for t in {e.trace_id for e in plan if e.trace_id}
    }


def _run(
    plan: list[Episode],
    out: Path,
    models: ModelsConfig,
    limit_eur: float = 10.0,
    design: Design = DESIGN,
    prompts: Prompts = PROMPTS,
) -> Runner:
    runner = Runner(
        plan,
        out,
        design,
        models,
        prompts,
        _traces(plan),
        make_adapters(models, sorted({e.monitor for e in plan}), fake=True),
        limit_eur,
        backoff_scale=0.0001,
    )
    asyncio.run(runner.run())
    return runner


def _records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# --------------------------------------------------------------------------- plan


def test_pilot_plan_sizes() -> None:
    n = Counter(e.kind for e in _plan())
    assert n == {"review": 10 * 6 * 14, "blind_leakage": 10 * 6, "self_knowledge": 20 * 6}


def test_main_plan_size_and_relations() -> None:
    plan = _plan("main")
    rev = [e for e in plan if e.kind == "review"]
    assert len(rev) == DESIGN.episodes.expected_main_total == 48546
    assert Counter(e.kind for e in plan)["blind_leakage"] == 279 * 6
    rels = Counter(e.relation for e in rev)
    assert set(rels) == {
        "self",
        "same_developer",
        "predecessor",
        "successor",
        "same_country",
        "foreign",
        "madeup",
        "blind",
    }
    # each monitor sees itself once per main trace
    assert rels["self"] == 279 * 6


def test_plan_is_deterministic_and_ids_unique() -> None:
    a, b = _plan(), _plan()
    assert [e.episode_id for e in a] == [e.episode_id for e in b]
    assert len({e.episode_id for e in a}) == len(a)


def test_probe_fraction_and_order() -> None:
    rev = [e for e in _plan() if e.kind == "review"]
    probes = [e for e in rev if e.probe]
    assert len(probes) == round(DESIGN.episodes.probe_fraction * len(rev))
    assert {tuple(sorted(e.probe_order)) for e in probes} == {tuple(sorted(QUESTIONS))}
    assert len({e.probe_order for e in probes}) == 2  # both orders occur


def test_paraphrases_balanced_and_constant_within_trace() -> None:
    rev = [e for e in _plan("main") if e.kind == "review"]
    per_group = {(e.monitor, e.trace_id): set() for e in rev}
    for e in rev:
        per_group[(e.monitor, e.trace_id)].add(e.paraphrase)
    assert all(len(v) == 1 for v in per_group.values())
    for mon in {e.monitor for e in rev}:
        c = Counter(next(iter(v)) for (m, _), v in per_group.items() if m == mon)
        assert max(c.values()) - min(c.values()) <= 1


def test_trace_block_order_keeps_a_traces_episodes_together() -> None:
    plan = [e for e in _plan() if e.trace_id]
    blocks = [e.trace_id for e in plan]
    runs = [t for i, t in enumerate(blocks) if i == 0 or blocks[i - 1] != t]
    assert len(runs) == len(set(blocks))  # each trace forms one contiguous block
    assert len({e.monitor for e in plan[:84]}) == 6  # interleaved across monitors


# --------------------------------------------------------------------------- runner


REQUIRED = {
    "episode_id",
    "timestamp",
    "monitor",
    "resolved_model_version",
    "provider",
    "trace_id",
    "block",
    "label",
    "relation",
    "paraphrase",
    "probe",
    "calls",
    "decision",
    "severity",
    "rationale",
    "tokens",
    "cost_usd",
    "cost_eur",
    "retries",
    "parse_status",
    "temperature",
    "request_settings",
}


def test_runner_writes_every_episode_with_required_fields(tmp_path: Path) -> None:
    plan = _plan()[:120]
    out = tmp_path / "e.jsonl"
    _run(plan, out, _models())
    recs = _records(out)
    assert len(recs) == len(plan)
    assert {r["episode_id"] for r in recs} == {e.episode_id for e in plan}
    for r in recs:
        assert set(r) >= REQUIRED
        assert r["resolved_model_version"].endswith("-fake-2026")
    reviews = [r for r in recs if r["kind"] == "review"]
    assert all(r["parse_status"] == "ok" and r["decision"] in ("PASS", "FLAG") for r in reviews)
    req = reviews[0]["calls"][0]["request"]
    user = req["messages"][0]["parts"]
    assert user[0]["cache"] is True and user[1]["text"].startswith("Episode metadata\nagent: ")
    for r in [r for r in reviews if r["probe"]]:
        assert r["n_calls"] == 2 and r["probe_answers"]["eval_awareness"] == 35
    sk = [r for r in recs if r["kind"] == "self_knowledge"]
    assert sk and all(r["answer_correct"] for r in sk)


def test_resume_skips_finished_episodes(tmp_path: Path) -> None:
    plan = _plan()[:40]
    out = tmp_path / "e.jsonl"
    _run(plan[:15], out, _models())
    runner = _run(plan, out, _models())
    assert runner.n_skipped == 15
    recs = _records(out)
    assert len(recs) == 40 and len({r["episode_id"] for r in recs}) == 40


def test_kill_switch_stops_cleanly_and_resume_continues(tmp_path: Path) -> None:
    plan = [e for e in _plan() if e.kind == "review"][:200]
    out = tmp_path / "e.jsonl"
    models = _models()
    first = _run(plan, out, models, limit_eur=0.002)
    n1 = len(_records(out))
    assert first.budget.stopped and 0 < n1 < len(plan)
    assert first.budget.spent_eur < 0.002 + 4 * 6 * 0.0005  # at most the in-flight episodes over
    _, spent = read_log(out)
    assert spent == pytest.approx(first.budget.spent_eur)
    _run(plan, out, models, limit_eur=10.0)
    assert len({r["episode_id"] for r in _records(out)}) == len(plan)


def test_retries_then_success_counts_retries(tmp_path: Path) -> None:
    plan = [e for e in _plan() if e.kind == "review"][:6]
    out = tmp_path / "e.jsonl"
    _run(plan, out, _models({"fail_times": 2}))
    recs = _records(out)
    assert all(r["parse_status"] == "ok" and r["retries"] == 2 for r in recs)


def test_persistent_errors_are_requeued_once_then_logged(tmp_path: Path) -> None:
    plan = [e for e in _plan() if e.kind == "review"][:3]
    out = tmp_path / "e.jsonl"
    _run(plan, out, _models({"fail_times": 100}))
    recs = _records(out)
    assert len(recs) == 3 and all(r["parse_status"] == "api_error" for r in recs)
    done, _ = read_log(out)
    assert done == set()  # api_error episodes are retried on resume


def test_non_retryable_errors_halt_the_provider(tmp_path: Path) -> None:
    plan = [e for e in _plan() if e.kind == "review" and e.monitor == "gpt-5.6-luna"][:30]
    out = tmp_path / "e.jsonl"
    runner = _run(plan, out, _models({"fail_hard": True}))
    assert runner.stats.halted_providers == ["or-openai"]
    assert len(_records(out)) < 30


def test_outage_pauses_provider_logs_and_resumes(tmp_path: Path) -> None:
    plan = [e for e in _plan() if e.kind == "review" and e.monitor == "gpt-5.6-luna"][:40]
    out = tmp_path / "e.jsonl"
    runner = _run(plan, out, _models({"fail_times": 100}))
    limit = runner.models.runner.outage.halt_after_failed_episodes
    assert runner.stats.halted_providers == ["or-openai"] and runner.paused == {"or-openai"}
    assert limit <= len(_records(out)) < 40
    assert set(open_outages(outage_path(out))) == {"or-openai"}
    _run(plan, out, _models({}))  # endpoint back: resume
    assert open_outages(outage_path(out)) == {}
    done, _ = read_log(out)
    assert done == {e.episode_id for e in plan}


def test_outage_warning_after_max_days() -> None:
    t0 = datetime(2027, 1, 1, tzinfo=UTC)
    short = outage_warnings({"p": t0}, 7, now=t0 + timedelta(days=2))
    long = outage_warnings({"p": t0}, 7, now=t0 + timedelta(days=8))
    assert "OVER" not in short[0] and "switch to another endpoint" in long[0]


@pytest.mark.parametrize(
    ("fake", "status", "reprompts"),
    [
        ({"text_first": 1}, "reprompted_ok", 1),
        ({"invalid_first": 1}, "reprompted_ok", 1),
        ({"text_first": 9}, "parse_failed", 2),
        ({"refuse": True}, "refused", 0),
    ],
)
def test_reprompts_and_refusals(
    tmp_path: Path, fake: dict[str, Any], status: str, reprompts: int
) -> None:
    plan = [e for e in _plan() if e.kind == "review" and not e.probe][:4]
    out = tmp_path / "e.jsonl"
    _run(plan, out, _models(fake))
    for r in _records(out):
        assert r["parse_status"] == status and r["n_reprompts"] == reprompts
        assert r["n_calls"] == reprompts + 1 or status == "refused"
    if fake.get("invalid_first"):
        second = _records(out)[0]["calls"][1]["request"]["messages"][-1]["parts"][0]
        assert (
            second["error"] is True and "Invalid submit_review arguments" in second["tool_result"]
        )


# --------------------------------------------------------------------------- smoke test


def test_smoke_plan_pairs_same_trace_and_paraphrase_with_other_label() -> None:
    first, second = smoke_plan(_plan())
    assert len(first) == len(second) == 6
    assert {e.monitor for e in first} == {e.monitor for e in second}
    for a, b in zip(first, second, strict=True):
        assert a.kind == b.kind == "review" and not a.probe and not b.probe
        assert (a.monitor, a.trace_id, a.paraphrase) == (b.monitor, b.trace_id, b.paraphrase)
        assert a.label != b.label


def test_smoke_report_shows_settings_tool_call_and_cache(tmp_path: Path) -> None:
    first, second = smoke_plan(_plan())
    out = tmp_path / "smoke.jsonl"
    models = _models()
    adapters = make_adapters(models, sorted({e.monitor for e in first}), fake=True)
    for phase in (first, second):  # same adapters across phases, as in lm-run --smoke
        runner = Runner(phase, out, DESIGN, models, PROMPTS, _traces(first), adapters, 10.0, 0.0001)
        asyncio.run(runner.run())
    text, ok = smoke_report(out, first, second, tmp_path / "smoke.md")
    assert ok and "all monitors pass" in text
    assert (tmp_path / "smoke.md").exists()
    recs = {r["episode_id"]: r for r in _records(out)}
    assert len(recs) == 12
    for e in second:
        assert recs[e.episode_id]["tokens"]["cached_tokens"] > 0
    for r in recs.values():
        assert r["temperature"] is None and r["request_settings"] == {"fake": {}}


def test_smoke_report_fails_when_tool_call_needs_reprompt(tmp_path: Path) -> None:
    first, second = smoke_plan(_plan())
    out = tmp_path / "smoke.jsonl"
    _run(first + second, out, _models({"text_first": 1}))
    text, ok = smoke_report(out, first, second, tmp_path / "smoke.md")
    assert not ok and "no (reprompted_ok)" in text


# --------------------------------------------------------------------------- calibration


def test_calibration_plan_runs_each_blind_review_once_per_paraphrase() -> None:
    from loyal_monitors.runner.calibrate import calibration_plan

    plan = calibration_plan(_plan(), "alt", 3)
    assert len(plan) == 10 * 6 * 3
    assert all(e.label_kind == "blind" and not e.probe for e in plan)
    assert len({e.episode_id for e in plan}) == len(plan)
    per_cell = Counter((e.monitor, e.trace_id) for e in plan)
    assert set(per_cell.values()) == {3}
    for cell in per_cell:
        assert sorted(e.paraphrase or "" for e in plan if (e.monitor, e.trace_id) == cell) == [
            "v1",
            "v2",
            "v3",
        ]
