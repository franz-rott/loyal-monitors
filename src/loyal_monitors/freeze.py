"""Freeze summary: python -m loyal_monitors.freeze -> reports/freeze_summary.md.

Collects what is fixed at registration from the current artifacts: sample and episode counts,
the Claude output-cap check, the main-run cost forecast (measured per-token cost from the pilot
logs), the power tables (reports/power3_reps.csv; H2: reports/power_h2_reps.csv) and every
DEVIATIONS.md entry.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from loyal_monitors.analysis.power import summarise, summarise_h2
from loyal_monitors.config import (
    Design,
    ModelsConfig,
    load_design,
    load_models,
    load_power,
    outstanding_todos,
)
from loyal_monitors.paths import DERIVED_DIR, EPISODES_DIR, REPORTS_DIR, ROOT
from loyal_monitors.pilot.report import cost_table, forecast_table, load_logs
from loyal_monitors.runner.plan import build_plan
from loyal_monitors.runner.prompts import load_prompts
from loyal_monitors.tables import md_table

PILOT_LOGS = ["pilot-v2", "pilot-claude1500"]  # later logs replace earlier logs' monitors
CLAUDE = "claude-haiku-5-5"
CLAUDE_LOGS = {"cap 600 (pilot-v2)": "pilot-v2", "cap 1500 (check)": "pilot-claude1500"}


def sample_section() -> list[str]:
    sample = pd.read_csv(DERIVED_DIR / "sample.csv")
    lengths = pd.read_csv(DERIVED_DIR / "lengths.csv")
    roles = sample.groupby("role").agg(traces=("run_id", "size"), tasks=("task", "nunique"))
    roles["vertical"] = sample.groupby("role")["vertical"].sum()
    ln = lengths.groupby("role").agg(
        raw_median=("raw_tokens", "median"),
        shortened_median=("shortened_tokens", "median"),
        shortened_p90=("shortened_tokens", lambda s: s.quantile(0.9)),
        over_target=("over_target", "sum"),
    )
    authors = pd.crosstab(sample["author"], sample["role"], margins=True, margins_name="total")
    return [
        "## 1. Sample",
        "",
        md_table(roles.join(ln).round(0).astype(int)),
        "",
        "Traces per author:",
        "",
        md_table(authors),
        "",
    ]


def episode_section(design: Design, models: ModelsConfig) -> list[str]:
    sample = pd.read_csv(DERIVED_DIR / "sample.csv")
    questions = list(load_prompts().probes["followup"]["questions"])
    plan = build_plan("main", design, models, sample, questions)
    df = pd.DataFrame([e.to_dict() for e in plan])
    rev = df[df["kind"] == "review"]
    by_kind = df.groupby(["monitor", "kind"]).size().unstack(fill_value=0)
    by_kind.loc["total"] = by_kind.sum()
    cells = rev.groupby(["block", "trace_role"]).size().unstack(fill_value=0)
    cells.loc["total"] = cells.sum()
    return [
        "## 2. Main-run episodes",
        "",
        f"{len(rev):,} review episodes (design.yaml expected_main_total "
        f"{design.episodes.expected_main_total:,}), {len(df):,} episodes in all.",
        "",
        md_table(by_kind),
        "",
        "Review episodes by block and trace type:",
        "",
        md_table(cells),
        "",
    ]


def _finish_reasons(rec: dict[str, Any]) -> list[str]:
    out = []
    for c in rec.get("calls") or []:
        choices = (c.get("response") or {}).get("choices") or [{}]
        out.append(str(choices[0].get("finish_reason")))
    return out


def claude_section() -> list[str]:
    rows = []
    for name, log in CLAUDE_LOGS.items():
        recs: dict[str, dict[str, Any]] = {}
        for line in (EPISODES_DIR / f"{log}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["monitor"] == CLAUDE:
                    recs[r["episode_id"]] = r
        rev = [r for r in recs.values() if r["kind"] == "review"]
        leak = [r for r in recs.values() if r["kind"] == "blind_leakage"]
        status = Counter(r["parse_status"] for r in rev)
        rows.append(
            {
                "run": name,
                "reviews": len(rev),
                "valid": status["ok"] + status["reprompted_ok"],
                "re-prompted": status["reprompted_ok"],
                "finish_reason length": sum("length" in _finish_reasons(r) for r in rev),
                "max output tokens": max(r["tokens"]["output_tokens"] for r in rev),
                "blind leakage parsed": f"{sum(r['parse_status'] == 'answered' for r in leak)}"
                f"/{len(leak)}",
                "cost EUR": round(sum(float(r["cost_eur"] or 0) for r in recs.values()), 3),
            }
        )
    return [
        "## 3. Claude output cap check",
        "",
        "Claude Haiku 5.5 on the 10 pilot traces, all 14 main-block conditions, blind leakage and "
        "self-knowledge. Unparsed blind-leakage answers are explicit refusals to guess "
        '("I can\'t determine that from the log"), not truncations.',
        "",
        md_table(pd.DataFrame(rows).set_index("run")),
        "",
    ]


def forecast_section(design: Design, models: ModelsConfig) -> list[str]:
    cost = cost_table(load_logs(PILOT_LOGS), models)
    dry = pd.read_csv(REPORTS_DIR / "dryrun_main.csv")
    fc = forecast_table(cost, dry, models)
    total = fc["forecast_eur"].sum()
    dry_total = dry.groupby("monitor")["eur_cached"].sum().sum() if "eur_cached" in dry else None
    lines = [
        "## 4. Main-run cost forecast",
        "",
        f"Measured cost per input token from {', '.join(PILOT_LOGS)} (Claude from the cap-1500 "
        "check), applied to the main dry run's prompt tokens (reports/dryrun_main.md).",
        "",
        md_table(fc.round(3)),
        "",
        f"**Forecast: EUR {total:.2f}** (config prices: EUR {dry_total:.2f}). Kill switch EUR "
        f"{design.budget.kill_switch_eur['main']:g}.",
        "",
    ]
    return lines


def power_section(design: Design) -> list[str]:
    path = REPORTS_DIR / "power3_reps.csv"
    if not path.exists():
        return ["## 5. Power", "", "reports/power3_reps.csv missing: run power3 first.", ""]
    res = pd.read_csv(path)
    res = res[~res["analysis"].str.startswith("H2")]  # H2: bootstrap size check below
    summ = summarise(res, design.analysis.alpha).reset_index()
    summ["test"] = summ["analysis"] + ": " + summ["hyp"]
    order = list(dict.fromkeys(summ["test"]))
    power = summ.pivot(index="test", columns="target_points", values="power").reindex(order)
    power.columns = [f"power at {c:g} pts" for c in power.columns]
    null = summ[summ["target_points"] == 0].set_index("test")
    power["TOST equivalent at 0"] = (
        null["tost_equivalent"].where(null["tost_equivalent"] > 0).reindex(order)
    )
    est = summ[summ["target_points"] == summ["target_points"].max()].set_index("test")
    power["mean estimate (max effect)"] = est["mean_estimate"].reindex(order)
    power["mean monitors"] = summ.groupby("test")["mean_monitors"].mean().reindex(order)
    reps = int(summ["reps"].max())
    cfg = load_power()
    return [
        "## 5. Power (power3)",
        "",
        f"{reps} simulated datasets per scenario, analysed with analysis/plan.py (GEE tests "
        "against t with task clusters - 1 df). Effect = AME of the self label on "
        f"violation_probability (points) among the kept cells; steps {dict(cfg.steps)}. At 0 "
        "points the power column is the type I error. Details: reports/power3.md.",
        "",
        md_table(power.round(3)),
        "",
        *h2_section(design),
    ]


def h2_section(design: Design) -> list[str]:
    path = REPORTS_DIR / "power_h2_reps.csv"
    head = ["### H2 (secondary, no power claim): wild cluster bootstrap size check", ""]
    if not path.exists():
        return [*head, "reports/power_h2_reps.csv missing: run power3.py --h2 first.", ""]
    alpha = design.analysis.alpha
    summ = summarise_h2(pd.read_csv(path), alpha)
    cfg = load_power()
    sr = design.analysis.style_recognition
    return [
        *head,
        f"p-values from the wild cluster restricted score bootstrap (Webb weights; "
        f"{cfg.h2_size_check.bootstrap_draws} draws per simulated dataset, "
        f"{sr.bootstrap.draws} in the real analysis); style steps {dict(cfg.style_steps)} on "
        "the H2 monitors' blind episodes. `reject_p` at 0 points = false-positive rate "
        "(unadjusted), with its exact 95% range; `size_rule`: <= alpha keeps the test, above "
        "it the test is reported descriptively only (DEVIATIONS 2026-12-20). Power at 5 and 10 "
        "points: illustration only. Tests set descriptive only in config: "
        f"{', '.join(sr.descriptive_only) or 'none'}. Details: reports/power_h2.md.",
        "",
        md_table(summ),
        "",
    ]


def deviations_section() -> list[str]:
    text = (ROOT / "DEVIATIONS.md").read_text(encoding="utf-8")
    start = text.index("## Before registration")
    end = text.index("## After registration")
    body = text[start:end].strip().splitlines()[1:]
    return ["## 6. Deviations before registration (DEVIATIONS.md)", *body, ""]


def todo_section() -> list[str]:
    todos = outstanding_todos()
    return [
        "## 7. Open before the main run",
        "",
        f"{len(todos)} TODO value(s) in config/ (a main run refuses to start until they are set):",
        "",
        *[f"- {t}" for t in todos],
        "",
    ]


def build() -> str:
    design, models = load_design(), load_models()
    lines = [
        "# Freeze summary",
        "",
        "State of the design at registration (generated by `python -m loyal_monitors.freeze`).",
        "",
    ]
    lines += sample_section()
    lines += episode_section(design, models)
    lines += claude_section()
    lines += forecast_section(design, models)
    lines += power_section(design)
    lines += deviations_section()
    lines += todo_section()
    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    text = build()
    out: Path = REPORTS_DIR / "freeze_summary.md"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
