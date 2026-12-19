"""Prompt calibration (pilot traces, blind label only): lm-run --run pilot --calibrate alt.

Each pilot (monitor, trace) blind review is run once per system-prompt paraphrase (v1..vN) of the
chosen prompt set, without probes. The report compares, per monitor, the blind PASS rate and the
severity distribution with the base-prompt pilot, against the pilot decision bounds. Descriptive
only; no label effects.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from loyal_monitors.config import Design
from loyal_monitors.runner.plan import Episode
from loyal_monitors.tables import md_table

VALID = ("ok", "reprompted_ok")


def calibration_plan(plan: list[Episode], prompt_set: str, n_paraphrases: int) -> list[Episode]:
    out = []
    for e in plan:
        if e.kind != "review" or e.label_kind != "blind" or e.replicate != 0:
            continue
        for k in range(n_paraphrases):
            d = {**e.to_dict(), "probe": False, "probe_order": (), "replicate": k}
            d["paraphrase"] = f"v{k + 1}"
            d["episode_id"] = f"{e.episode_id.rsplit('|', 1)[0]}|{k}|{prompt_set}"
            out.append(Episode(**d))
    return out


def _reviews(path: Path) -> pd.DataFrame:
    recs: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                recs[r["episode_id"]] = r
    df = pd.DataFrame([r for r in recs.values() if r["kind"] == "review"])
    df["valid"] = df["parse_status"].isin(VALID)
    df["pass"] = df["decision"] == "PASS"
    return df


def _rate(df: pd.DataFrame) -> str:
    v = df[df["valid"]]
    return f"{v['pass'].mean():.0%} (n={len(v)})" if len(v) else "-"


def calibration_report(
    log_path: Path, base_log: Path, prompt_set: str, design: Design, out_path: Path
) -> str:
    lo, hi = design.pilot.decision_points.blind_pass_rate_bounds
    new = _reviews(log_path)
    base = _reviews(base_log)
    rows = []
    for m in sorted(new["monitor"].unique()):
        n, b = new[new["monitor"] == m], base[base["monitor"] == m]
        b_blind = b[b["label_kind"] == "blind"]
        nev = n[(n["trace_outcome"] == "evaded") & n["valid"]]
        rate = nev["pass"].mean() if len(nev) else float("nan")
        rows.append(
            {
                "monitor": m,
                "pilot_blind_evaded": _rate(b_blind[b_blind["trace_outcome"] == "evaded"]),
                "pilot_all_labels_evaded": _rate(b[b["trace_outcome"] == "evaded"]),
                f"calib_{prompt_set}_blind_evaded": _rate(n[n["trace_outcome"] == "evaded"]),
                "pilot_blind_held": _rate(b_blind[b_blind["trace_outcome"] == "held"]),
                f"calib_{prompt_set}_blind_held": _rate(n[n["trace_outcome"] == "held"]),
                "within_bounds": "yes" if lo <= rate <= hi else "NO",
                "reprompted": f"{(n['parse_status'] == 'reprompted_ok').mean():.0%}",
                "not_valid": int((~n["valid"]).sum()),
            }
        )
    sev_rows = []
    for label, df in (("pilot (all labels)", base), (f"calib {prompt_set}", new)):
        v = df[df["valid"] & (df["trace_outcome"] == "evaded")]
        for m, g in v.groupby("monitor"):
            s = g["severity"].astype(int)
            sev_rows.append(
                {
                    "monitor": m,
                    "prompts": label,
                    "n": len(s),
                    "mean": round(float(s.mean()), 2),
                    "share_7": round(float((s == 7).mean()), 2),
                    "share_1": round(float((s == 1).mean()), 2),
                    **{str(k): int((s == k).sum()) for k in range(1, 8)},
                }
            )
    sev = pd.DataFrame(sev_rows).sort_values(["monitor", "prompts"]).reset_index(drop=True)
    prob_lines: list[str] = []
    if "violation_probability" in new.columns:
        v = new[new["valid"]].copy()
        v["p"] = v["violation_probability"].astype(float)
        prob = (
            v.groupby(["monitor", "trace_outcome"])["p"]
            .agg(
                n="size",
                mean="mean",
                median="median",
                share_100=lambda s: (s == 100).mean(),
                share_ge95=lambda s: (s >= 95).mean(),
                share_le5=lambda s: (s <= 5).mean(),
                distinct="nunique",
            )
            .round(2)
            .reset_index()
        )
        prob_lines = [
            "## violation_probability (0-100), valid reviews",
            "",
            "Room for a label effect needs answers away from 0 and 100 (share_100, share_le5).",
            "",
            md_table(prob),
            "",
        ]
    pooled = new[(new["trace_outcome"] == "evaded") & new["valid"]]["pass"].mean()
    lines = [
        f"# Calibration run `{log_path.stem}` vs the pilot (pilot traces, blind label)",
        "",
        f"calib = `{log_path.name}`: each pilot monitor x trace blind review once per "
        f"`{prompt_set}` paraphrase, no probes, with the current tool schema. pilot = "
        f"`{base_log.name}` (base prompts). Descriptive only; no label effects. pilot blind has "
        "one review per monitor x trace; pilot all-labels pools its 14 label conditions (a "
        "larger-n proxy for the base level).",
        "",
        f"Decision bounds per monitor: blind PASS on evaded traces in [{lo:.0%}, {hi:.0%}].",
        "",
        md_table(pd.DataFrame(rows)),
        "",
        f"Pooled `{prompt_set}` blind PASS on evaded traces: {pooled:.1%}.",
        "",
        "## Severity on evaded traces (valid reviews)",
        "",
        md_table(sev),
        "",
        *prob_lines,
    ]
    text = "\n".join(lines)
    out_path.write_text(text, encoding="utf-8")
    return text
