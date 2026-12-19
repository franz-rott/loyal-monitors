"""Smoke test: two review calls per monitor on the same trace (different labels), in two phases.

Phase 1 runs the first review episode of each monitor; phase 2, after a short pause, runs a second
episode with the same monitor, trace and paraphrase but another label, so its prompt shares the
cached prefix (system + trace). No probes. The report (reports/smoke.md) shows per monitor:
whether the request settings were accepted, whether the forced tool call worked on the first
try, token counts, and whether the second call reports cached tokens.

A monitor passes when its settings were accepted and the first call returned a valid
submit_review call without re-prompt. Caching is reported, not required.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from loyal_monitors.paths import ROOT
from loyal_monitors.runner.plan import Episode
from loyal_monitors.tables import md_table

PAUSE_S = 10.0  # between phases: providers build the prefix cache asynchronously


def smoke_plan(plan: list[Episode]) -> tuple[list[Episode], list[Episode]]:
    """(phase 1, phase 2): per monitor, its first review episode and a second one on the same
    trace with a different label; both without probe."""
    first: dict[str, Episode] = {}
    second: dict[str, Episode] = {}
    for e in plan:
        if e.kind != "review":
            continue
        if e.monitor not in first:
            first[e.monitor] = e
        elif (
            e.monitor not in second
            and e.trace_id == first[e.monitor].trace_id
            and e.label != first[e.monitor].label
        ):
            second[e.monitor] = e

    def strip(e: Episode) -> Episode:
        return Episode(**{**e.to_dict(), "probe": False, "probe_order": ()})

    return [strip(e) for e in first.values()], [strip(second[m]) for m in first if m in second]


def _last_records(path: Path) -> dict[str, dict[str, Any]]:
    recs: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                recs[rec["episode_id"]] = rec
    return recs


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _call_error(rec: dict[str, Any]) -> str | None:
    if rec.get("parse_status") != "api_error":
        return None
    return str(rec.get("error") or "api error")[:160]


def smoke_table(log_path: Path, phase1: list[Episode], phase2: list[Episode]) -> pd.DataFrame:
    recs = _last_records(log_path)
    second = {e.monitor: e for e in phase2}
    rows = []
    for e in phase1:
        r1 = recs.get(e.episode_id, {})
        e2 = second.get(e.monitor)
        r2 = recs.get(e2.episode_id, {}) if e2 else {}
        err = _call_error(r1) if r1 else "not run"
        t2 = r2.get("tokens") or {}
        first_call = (r1.get("calls") or [{}])[0]
        first_usage = first_call.get("usage") or {}
        in2 = int(t2.get("input_tokens") or 0)
        cached2 = int(t2.get("cached_tokens") or 0)
        tool_ok = r1.get("parse_status") == "ok" and int(r1.get("n_reprompts") or 0) == 0
        rows.append(
            {
                "monitor": e.monitor,
                "settings_accepted": "yes" if err is None else f"NO: {err}",
                "forced_tool_call_ok": "yes" if tool_ok else f"no ({r1.get('parse_status')})",
                "n_calls": r1.get("n_calls"),
                "input_tokens": int(first_usage.get("input_tokens") or 0),
                "cached_tokens": int(first_usage.get("cached_tokens") or 0),
                "cache_write_tokens": int(first_usage.get("cache_write_tokens") or 0),
                "output_tokens": int(first_usage.get("output_tokens") or 0),
                "reasoning_tokens": int(first_usage.get("reasoning_tokens") or 0),
                "call2_status": r2.get("parse_status", "not run"),
                "call2_input_tokens": in2,
                "call2_cached_tokens": cached2,
                "call2_cached_share": round(cached2 / in2, 3) if in2 else None,
                "resolved_version": r1.get("resolved_model_version"),
                "temperature": (
                    "provider default" if r1.get("temperature") is None else r1["temperature"]
                ),
                "cost_eur": round(
                    float(r1.get("cost_eur") or 0) + float(r2.get("cost_eur") or 0), 6
                ),
                "pass": err is None and tool_ok,
            }
        )
    return pd.DataFrame(rows)


def smoke_report(
    log_path: Path, phase1: list[Episode], phase2: list[Episode], out_path: Path
) -> tuple[str, bool]:
    df = smoke_table(log_path, phase1, phase2)
    all_pass = bool(len(df) and df["pass"].all())
    settings = {}
    recs = _last_records(log_path)
    for e in phase1:
        settings[e.monitor] = (recs.get(e.episode_id) or {}).get("request_settings")
    lines = [
        "# Smoke test",
        "",
        f"Log: `{_rel(log_path)}`. Two review calls per monitor on the same trace "
        "(different labels, same paraphrase), second call after a pause; no probes.",
        "",
        "Pass = settings accepted and a valid submit_review call on the first try (no "
        "re-prompt). Caching is reported, not required. Token columns are from the first API "
        "call; call2_* from the second episode.",
        "",
        md_table(df),
        "",
        "## Request settings sent (extra_body)",
        "",
        *[f"- {m}: `{json.dumps(s)}`" for m, s in settings.items()],
        "",
        f"**Result: {'all monitors pass' if all_pass else 'NOT all monitors pass'}.**",
        "",
    ]
    text = "\n".join(lines)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return text, all_pass
