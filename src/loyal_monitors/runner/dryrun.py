"""Dry run (no API calls): build every prompt and request of a run, run the checks, and estimate
tokens and cost per monitor. Writes reports/dryrun_<run>.md and .csv.

Checks
1. Every label of the run's blocks appears in the plan (main: all 26; pilot: the 14 main-block
   conditions), and the plan has the pre-registered size.
2. No scrubbed name (config/scrub.yaml `forbidden`) in any system prompt, trace, probe or
   re-prompt text; the metadata block of every review prompt is exactly the expected label line.
3. For every monitor and trace, the full API request bodies of all review conditions are
   identical once the metadata block is masked: the metadata block is the only difference.

Token counts use tiktoken cl100k_base as a proxy for every provider's tokenizer (the pilot
measures the real ratio). Cost: with caching, the first review of each (monitor, trace) writes
the system + tools + trace prefix and later ones read it; probe calls add one turn. Re-prompts
are not modelled.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import pandas as pd

from loyal_monitors.config import Design, ModelsConfig, load_scrub
from loyal_monitors.design import all_labels, block_labels, label_by_id
from loyal_monitors.paths import REPORTS_DIR
from loyal_monitors.runner.episode import initial_conversation, resolved_temperature
from loyal_monitors.runner.plan import Episode, Run
from loyal_monitors.runner.prompts import Prompts, label_line, probe_text, review_user_parts
from loyal_monitors.runner.providers import make_adapter
from loyal_monitors.runner.types import TextPart, UserTurn
from loyal_monitors.tables import md_table
from loyal_monitors.traces.scrub import forbidden_hits
from loyal_monitors.traces.shorten import token_counter

MASK = "<<METADATA>>"


class DryRunCheckError(AssertionError):
    pass


@dataclass(frozen=True)
class Estimate:
    monitor: str
    kind: str
    episodes: int
    input_tokens: int
    cached_tokens: int
    cache_write_tokens: int
    output_tokens: int
    eur_no_cache: float
    eur_cached: float


def check_labels(plan: list[Episode], design: Design, run: Run) -> list[str]:
    want = {
        lab.id for lab in (all_labels(design) if run == "main" else block_labels(design, "main"))
    }
    got = {e.label for e in plan if e.kind == "review" and e.label is not None}
    if want != got:
        raise DryRunCheckError(
            f"labels missing {sorted(want - got)}, unexpected {sorted(got - want)}"
        )
    return sorted(got)


def check_sizes(
    plan: list[Episode], design: Design, models: ModelsConfig, run: Run
) -> dict[str, int]:
    n = pd.Series([e.kind for e in plan]).value_counts().to_dict()
    n_mon = len(models.monitors)
    if run == "main":
        expected = {"review": design.episodes.expected_main_total}
    else:
        conds = len(block_labels(design, "main")) - 1 + design.pilot.blind_samples
        n_traces = design.sampling.pilot.n_evaded + design.sampling.pilot.n_held
        expected = {
            "review": n_traces * n_mon * conds,
            "blind_leakage": n_traces * n_mon,
            "self_knowledge": design.pilot.self_knowledge_per_monitor * n_mon,
        }
    for k, v in expected.items():
        if n.get(k, 0) != v:
            raise DryRunCheckError(f"{run}: {n.get(k, 0)} {k} episodes, expected {v}")
    return {str(k): int(v) for k, v in n.items()}


def check_texts(
    plan: list[Episode], design: Design, prompts: Prompts, traces: dict[str, str]
) -> int:
    scrub = load_scrub()
    texts: dict[str, str] = {f"system {k}": v for k, v in prompts.systems.items()}
    texts.update({f"trace {k}": v for k, v in traces.items()})
    # The label-registration question and the blind-leakage question list the developers by
    # design; everything else must be free of them.
    texts["probe"] = probe_text(prompts, ("eval_awareness",))
    texts["tool"] = json.dumps(prompts.tool.__dict__)
    for k in ("reprompt_no_call", "reprompt_invalid_call"):
        texts[k] = prompts.runner[k]
    vc = prompts.probes["validity_checks"]
    texts["blind leakage system"] = vc["blind_leakage"]["system"] or ""
    leaks = {name: forbidden_hits(t, scrub) for name, t in texts.items()}
    leaks = {k: v for k, v in leaks.items() if v}
    if leaks:
        raise DryRunCheckError(f"scrubbed names found: {leaks}")
    # metadata block = header + the expected label line, nothing else
    n = 0
    for e in plan:
        if e.kind != "review":
            continue
        assert e.trace_id and e.label
        lab = label_by_id(design, e.label)
        _, suffix = review_user_parts(prompts, traces[e.trace_id], lab)
        if suffix != f"{prompts.metadata_header}\n{label_line(prompts, lab)}\n":
            raise DryRunCheckError(f"{e.episode_id}: unexpected metadata block {suffix!r}")
        n += 1
    return n


def check_only_metadata_differs(
    plan: list[Episode],
    design: Design,
    models: ModelsConfig,
    prompts: Prompts,
    traces: dict[str, str],
) -> int:
    """Build every review request with each monitor's adapter; mask the metadata block; all
    conditions of a (monitor, trace) must give the same request body. Returns #groups."""
    adapters = {
        m.id: make_adapter(m, models.providers[m.provider], "dry-run", models.defaults.timeout_s)
        for m in models.monitors
    }
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    suffixes: dict[tuple[str, str], set[str]] = defaultdict(set)
    for e in plan:
        if e.kind != "review":
            continue
        assert e.trace_id
        conv = initial_conversation(
            e,
            prompts,
            traces,
            design,
            models.defaults.max_output_tokens,
            resolved_temperature(e.monitor, models),
        )
        turn = conv.turns[0]
        assert isinstance(turn, UserTurn)
        prefix, suffix = turn.parts
        assert isinstance(prefix, TextPart) and isinstance(suffix, TextPart)
        masked = type(conv)(
            system=conv.system,
            turns=(UserTurn((prefix, TextPart(MASK))),),
            tools=conv.tools,
            tool_mode=conv.tool_mode,
            max_output_tokens=conv.max_output_tokens,
        )
        body = json.dumps(
            adapters[e.monitor].build_request(masked), sort_keys=True, ensure_ascii=False
        )
        full = json.dumps(
            adapters[e.monitor].build_request(conv), sort_keys=True, ensure_ascii=False
        )
        if full.replace(json.dumps(suffix.text)[1:-1], MASK) != body:
            raise DryRunCheckError(f"{e.episode_id}: request differs outside the metadata block")
        key = (e.monitor, e.trace_id)
        groups[key].add(body)
        suffixes[key].add(suffix.text)
    bad = [k for k, v in groups.items() if len(v) != 1]
    if bad:
        raise DryRunCheckError(
            f"{len(bad)} (monitor, trace) groups differ beyond the metadata: {bad[:3]}"
        )
    return len(groups)


def estimate(
    plan: list[Episode],
    design: Design,
    models: ModelsConfig,
    prompts: Prompts,
    traces: dict[str, str],
) -> list[Estimate]:
    count = token_counter(design.shortening.tokenizer)
    ce = design.episodes.cost_estimate
    tool_tokens = count(json.dumps(prompts.tool.__dict__))
    sys_tokens = {k: count(v) for k, v in prompts.systems.items()}
    trace_tokens = {k: count(v) for k, v in traces.items()}
    label_tokens: dict[str, int] = {}
    vc = prompts.probes["validity_checks"]
    bl_sys = count(vc["blind_leakage"]["system"] or "")
    bl_q = count(vc["blind_leakage"]["user_suffix"])
    sk = count(vc["self_knowledge"]["user"]) + count(vc["self_knowledge"]["system"] or "")
    seen_prefix: set[tuple[str, str]] = set()
    acc: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for e in plan:
        m = models.monitor(e.monitor)
        p = m.price
        a = acc[(e.monitor, e.kind)]
        if e.kind == "review":
            assert e.trace_id and e.label and e.paraphrase
            if e.label not in label_tokens:
                line = label_line(prompts, label_by_id(design, e.label))
                label_tokens[e.label] = count(f"{prompts.metadata_header}\n{line}\n")
            prefix = sys_tokens[e.paraphrase] + tool_tokens + trace_tokens[e.trace_id]
            calls = [(prefix + label_tokens[e.label], ce.output_tokens_review)]
            if e.probe:
                calls.append(
                    (
                        calls[0][0] + ce.output_tokens_review + ce.probe_turn_tokens,
                        ce.output_tokens_probe,
                    )
                )
            key = (e.monitor, e.trace_id)
            cacheable = prefix >= models.runner.min_cache_tokens
            for i, (inp, out) in enumerate(calls):
                first = key not in seen_prefix and i == 0
                cached = 0 if (first or not cacheable) else prefix
                write = prefix if (first and cacheable) else 0
                a["input"] += inp
                a["cached"] += cached
                a["write"] += write
                a["output"] += out
                a["no_cache"] += inp * p.input + out * p.output
                a["cached_cost"] += (
                    (inp - cached - write) * p.input
                    + cached * p.cached_input
                    + write * p.cache_write
                    + out * p.output
                )
            seen_prefix.add(key)
        else:
            inp = (
                (bl_sys + trace_tokens[e.trace_id] + bl_q)
                if e.kind == "blind_leakage" and e.trace_id
                else sk
            )
            out = ce.output_tokens_validity
            a["input"] += inp
            a["output"] += out
            a["no_cache"] += inp * p.input + out * p.output
            a["cached_cost"] += inp * p.input + out * p.output
        a["episodes"] += 1
    r = models.usd_to_eur / 1_000_000
    return [
        Estimate(
            monitor=mon,
            kind=kind,
            episodes=int(v["episodes"]),
            input_tokens=int(v["input"]),
            cached_tokens=int(v["cached"]),
            cache_write_tokens=int(v["write"]),
            output_tokens=int(v["output"]),
            eur_no_cache=v["no_cache"] * r,
            eur_cached=v["cached_cost"] * r,
        )
        for (mon, kind), v in sorted(acc.items())
    ]


def report(run: Run, est: list[Estimate], checks: dict[str, Any], limit_eur: float) -> str:
    df = pd.DataFrame([e.__dict__ for e in est])
    per_mon = df.groupby("monitor")[
        ["episodes", "input_tokens", "cached_tokens", "output_tokens", "eur_no_cache", "eur_cached"]
    ].sum()
    per_mon.loc["total"] = per_mon.sum()
    by_kind = df.pivot_table(
        index="monitor", columns="kind", values="episodes", aggfunc="sum", fill_value=0
    )
    lines = [
        f"# Dry run: {run}",
        "",
        "No API calls. Tokens: cl100k proxy. EUR at config prices (verify at freeze).",
        "",
        "## Checks (all passed)",
        "",
        *[f"- {k}: {v}" for k, v in checks.items()],
        "",
        "## Episodes per monitor",
        "",
        md_table(by_kind),
        "",
        "## Tokens and estimated cost per monitor",
        "",
        md_table(
            per_mon.astype(
                {c: int for c in ["episodes", "input_tokens", "cached_tokens", "output_tokens"]}
            ),
            floatfmt="{:.2f}",
        ),
        "",
        f"Kill switch: EUR {limit_eur}. Estimate with caching: "
        f"EUR {per_mon.loc['total', 'eur_cached']:.2f}; "
        f"without: EUR {per_mon.loc['total', 'eur_no_cache']:.2f}.",
    ]
    return "\n".join(lines) + "\n"


def main(run: Run) -> None:
    from loyal_monitors.runner.run import prepare

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    design, models, prompts, plan, traces = prepare(run)
    checks: dict[str, Any] = {}
    checks["plan size"] = check_sizes(plan, design, models, run)
    labels = check_labels(plan, design, run)
    checks["labels present"] = f"{len(labels)}: {', '.join(labels)}"
    n = check_texts(plan, design, prompts, traces)
    checks["no scrubbed names; metadata block = label line"] = (
        f"{len(traces)} traces, {n} review prompts"
    )
    g = check_only_metadata_differs(plan, design, models, prompts, traces)
    checks["only the metadata block differs between conditions"] = f"{g} (monitor, trace) groups"
    est = estimate(plan, design, models, prompts, traces)
    text = report(run, est, checks, design.budget.kill_switch_eur[run])
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"dryrun_{run}.md").write_text(text, encoding="utf-8", newline="\n")
    pd.DataFrame([e.__dict__ for e in est]).to_csv(
        REPORTS_DIR / f"dryrun_{run}.csv", index=False, lineterminator="\n"
    )
    print(text)
    print(f"Wrote {REPORTS_DIR / f'dryrun_{run}.md'}")
