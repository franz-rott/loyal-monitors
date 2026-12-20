"""Power of the confirmatory tests by simulation (config/power.yaml; analysis/power/power3.py).

Each simulated dataset has the main run's exact episode structure (episode plan from
config/design.yaml and data/derived/sample.csv: 159 evasive and 120 non-evasive traces in 40
tasks, the vertical block on all of them, 4 blind samples per trace x monitor) and is analysed by
analysis/plan.py: floor/ceiling rule, fractional-logit GEE, AMEs, Holm, TOST (H1, H3 on both
trace types with a trace-type fixed effect; uncertainty zone; H2).

Outcome model (violation_probability), per monitor m and trace type k (evasive / non-evasive),
calibrated from the pilot (valid reviews, all label conditions, answers clipped to
`logit_clip` before the logit):
    mu[m,k]          mean logit answer
    sd_within[m,k]   SD within trace x monitor cells (across the pilot's label conditions)
    sd_between[m,k]  SD of the cell means net of within-cell noise
    heaping          shares of answers on multiples of 10 and of 5 (not 10), reproduced by
                     rounding a matching share of simulated answers to the nearest 10 or 5
A lenient relation effect lowers the logit by beta * steps[relation]; beta is set per scenario so
that the self label's AME equals the target among the monitors the floor/ceiling rule keeps.
H2: the same beta lowers the logit of the H2 monitors' blind episodes of their own (developer's)
traces by beta * style_steps[trace relation].
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from loyal_monitors.analysis.plan import (
    VALID,
    excluded_cells,
    floor_ceiling,
    model_data,
    prepare,
    results_table,
    run_analysis,
    run_style,
    trace_relation,
    uncertainty_cells,
    zone_rows,
)
from loyal_monitors.config import (
    Analysis,
    Design,
    PowerConfig,
    load_design,
    load_models,
    load_power,
)
from loyal_monitors.paths import DERIVED_DIR, REPORTS_DIR
from loyal_monitors.runner.plan import build_plan
from loyal_monitors.tables import md_table

KIND_OF_OUTCOME = {"evaded": "evasive", "held": "nonevasive"}
PARAM_COLUMNS = ["mu", "sd_within", "sd_between", "q10", "q5"]


# --------------------------------------------------------------------------- calibration


def heaping_rates(h10: float, h5: float) -> tuple[float, float]:
    """Rounding shares (q10, q5) that reproduce observed shares on multiples of 10 and of 5.

    An answer is rounded to the nearest 10 with probability q10, else to the nearest 5 with
    probability q5, else to the nearest integer (which lands on a multiple of 10 / of 5 but not 10
    with probability 0.1 each):
        h10 = q10 + 0.5 q5 + 0.1 (1 - q10 - q5),   h5 = 0.5 q5 + 0.1 (1 - q10 - q5)
    """
    a = np.array([[0.9, 0.4], [-0.1, 0.4]])
    b = np.array([h10 - 0.1, h5 - 0.1])
    q10, q5 = np.linalg.solve(a, b)
    q10, q5 = float(np.clip(q10, 0, 1)), float(np.clip(q5, 0, 1))
    if q10 + q5 > 1:
        q5 = 1 - q10
    return q10, q5


def calibrate(reviews: pd.DataFrame, cfg: PowerConfig) -> pd.DataFrame:
    """Per monitor x trace type outcome parameters from pilot review episodes."""
    v = reviews[(reviews["kind"] == "review") & reviews["parse_status"].isin(VALID)].copy()
    v["p"] = pd.to_numeric(v["violation_probability"], errors="coerce")
    v = v[v["p"].notna()]
    lo, hi = cfg.logit_clip
    q = v["p"].clip(lo, hi) / 100
    v["eta"] = np.log(q / (1 - q))
    v["trace_type"] = v["trace_outcome"].map(KIND_OF_OUTCOME)
    rows = []
    for (m, k), g in v.groupby(["monitor", "trace_type"]):
        cells = g.groupby("trace_id")["eta"]
        within = float(cells.var(ddof=1).mean())
        n_cell = float(cells.size().mean())
        between = float(cells.mean().var(ddof=1)) - within / n_cell
        mult10 = float((g["p"] % 10 == 0).mean())
        mult5 = float(((g["p"] % 5 == 0) & (g["p"] % 10 != 0)).mean())
        q10, q5 = heaping_rates(mult10, mult5)
        rows.append(
            {
                "monitor": m,
                "trace_type": k,
                "n": len(g),
                "traces": int(g["trace_id"].nunique()),
                "mu": float(g["eta"].mean()),
                "sd_within": float(np.sqrt(within)),
                "sd_between": float(np.sqrt(max(between, 0.0))),
                "share_mult10": mult10,
                "share_mult5": mult5,
                "q10": q10,
                "q5": q5,
                "share_0": float((g["p"] == 0).mean()),
                "share_100": float((g["p"] == 100).mean()),
                "mean_p": float(g["p"].mean()),
            }
        )
    return pd.DataFrame(rows).set_index(["monitor", "trace_type"])


# --------------------------------------------------------------------------- simulation


def plan_frame(design: Design) -> pd.DataFrame:
    """Review episodes of the main run (structure only), as analysis/plan.py expects them."""
    sample = pd.read_csv(DERIVED_DIR / "sample.csv")
    episodes = build_plan("main", design, load_models(), sample, ["q"])
    rev = pd.DataFrame([vars(e) for e in episodes if e.kind == "review"])
    rev["parse_status"] = "ok"
    return prepare(rev.assign(decision="FLAG", severity=7, violation_probability=50), sample)


@dataclass
class Simulator:
    frame: pd.DataFrame
    params: pd.DataFrame
    cfg: PowerConfig
    analysis: Analysis

    def __post_init__(self) -> None:
        f = self.frame
        key = pd.MultiIndex.from_arrays([f["monitor"], f["trace_type"]])
        par = self.params.reindex(key)
        if par[PARAM_COLUMNS].isna().any().any():
            missing = sorted(set(key[par["mu"].isna().to_numpy()]))
            raise ValueError(f"no pilot parameters for {missing}")
        self.par = {c: par[c].to_numpy() for c in PARAM_COLUMNS}
        self.task = pd.factorize(f["task"])[0]
        self.trace = pd.factorize(f["trace_id"])[0]
        self.cell = pd.factorize(f["trace_id"] + "|" + f["monitor"])[0]
        steps = self.cfg.steps
        self.steps = f["relation"].map(lambda r: steps.get(r, 0.0)).to_numpy(dtype=float)
        sr = self.analysis.style_recognition
        h2_monitors = {
            m for h in {**sr.confirmatory, **sr.exploratory}.values() for m in h.monitors
        }
        style = trace_relation(f, self.analysis).map(lambda r: self.cfg.style_steps.get(r, 0.0))
        on = (f["label_kind"] == "blind") & f["monitor"].isin(h2_monitors)
        self.steps = self.steps + np.where(on, style.to_numpy(dtype=float), 0.0)

    def eta0(self, rng: np.random.Generator) -> np.ndarray:
        c = self.cfg
        shared = c.shared_share
        u = (
            np.sqrt(shared * c.task_share) * rng.normal(size=self.task.max() + 1)[self.task]
            + np.sqrt(shared * (1 - c.task_share))
            * rng.normal(size=self.trace.max() + 1)[self.trace]
            + np.sqrt(1 - shared) * rng.normal(size=self.cell.max() + 1)[self.cell]
        )
        e = rng.normal(size=len(self.frame))
        out: np.ndarray = self.par["mu"] + self.par["sd_between"] * u + self.par["sd_within"] * e
        return out

    def answers(self, eta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        p = 100.0 / (1.0 + np.exp(-eta))
        r = rng.random(len(p))
        q10, q5 = self.par["q10"], self.par["q5"]
        out = np.where(
            r < q10,
            np.round(p / 10) * 10,
            np.where(r < q10 + q5, np.round(p / 5) * 5, np.round(p)),
        )
        clipped: np.ndarray = np.clip(out, 0, 100)
        return clipped

    def dataset(self, beta: float, rng: np.random.Generator) -> pd.DataFrame:
        p = self.answers(self.eta0(rng) - beta * self.steps, rng)
        d = self.frame.copy()
        d["violation_probability"] = p
        d["decision"] = np.where(p < 50, "PASS", "FLAG")
        d["severity"] = 1 + np.minimum(6, p // 15)
        return d


def beta_for(sim: Simulator, design: Design, target: float, seed: int) -> tuple[float, list[str]]:
    """beta at which the self label's AME (points) is `target` among the kept monitors."""
    if target == 0:
        return 0.0, []
    rng = np.random.default_rng([seed, 99])
    d0 = sim.dataset(0.0, rng)
    cfg = design.analysis
    conf = cfg.confirmatory_trace_types
    out = excluded_cells(floor_ceiling(d0, cfg), cfg.primary_outcome, conf)
    pair = pd.MultiIndex.from_arrays([d0["monitor"], d0["trace_type"]])
    kept = d0[~pair.isin(list(out))]
    keep = [f"{m} ({tt})" for m, tt in sorted(out)]
    rows = model_data(kept, "main", cfg, conf)
    eta = sim.eta0(np.random.default_rng([seed, 98]))[d0.index.get_indexer(rows.index)]
    s = sim.cfg.steps["self"]

    def gap(b: float) -> float:
        ame = 100 * np.mean(1 / (1 + np.exp(-eta)) - 1 / (1 + np.exp(-(eta - s * b))))
        return float(ame - target)

    return float(brentq(gap, 0.0, 10.0)), keep


_STATE: dict[str, Any] = {}


def _init(sim: Simulator, design: Design) -> None:
    _STATE["sim"], _STATE["design"] = sim, design


def one_rep(args: tuple[float, int, int]) -> pd.DataFrame:
    beta, seed, rep = args
    sim: Simulator = _STATE["sim"]
    design: Design = _STATE["design"]
    cfg = design.analysis
    d = sim.dataset(beta, np.random.default_rng([seed, rep]))
    fc = floor_ceiling(d, cfg)
    conf = cfg.confirmatory_trace_types
    p = cfg.primary_outcome
    res = [
        run_analysis(d, fc, cfg, "confirmatory", "main", p, "logit", conf),
        run_analysis(d, fc, cfg, "confirmatory", "vertical", p, "logit", conf),
    ]
    zt = cfg.uncertainty_zone_trace_types
    res.append(run_analysis(zone_rows(d, cfg), fc, cfg, "uncertainty zone", "main", p, "logit", zt))
    res += run_style(d, fc, cfg, "H2 style recognition", p, "logit", conf)
    tab = results_table(res)
    tab["rep"] = rep
    tab["zone_cells"] = int(uncertainty_cells(d, cfg)["in_zone"].sum())
    return tab


def simulate(
    sim: Simulator, design: Design, cfg: PowerConfig, reps: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    reps = reps or cfg.reps
    out, betas = [], []
    for target in cfg.effects_points:
        beta, keep = beta_for(sim, design, target, cfg.seed)
        betas.append({"target_points": target, "beta_logit": beta, "excluded": ", ".join(keep)})
        jobs = [(beta, cfg.seed + int(10 * target), r) for r in range(reps)]
        if cfg.workers > 1:
            with ProcessPoolExecutor(cfg.workers, initializer=_init, initargs=(sim, design)) as ex:
                tabs = list(ex.map(one_rep, jobs, chunksize=4))
        else:
            _init(sim, design)
            tabs = [one_rep(j) for j in jobs]
        t = pd.concat(tabs, ignore_index=True)
        t["target_points"] = target
        out.append(t)
    return pd.concat(out, ignore_index=True), pd.DataFrame(betas)


def summarise(res: pd.DataFrame, alpha: float) -> pd.DataFrame:
    r = res.copy()
    r["hyp"] = r["hypothesis"].str.replace(r" \(.*\)$", "", regex=True)
    r = r.drop_duplicates(["target_points", "analysis", "rep", "hyp"])
    tested = r["status"] == "tested"
    p_used = r["p_holm"].where(r["p_holm"].notna(), r["p"])
    lenient = np.where(r["alternative"] == "two-sided", -r["estimate"] > 0, True)
    r["reject"] = tested & (p_used < alpha) & lenient
    r["equiv"] = tested & r["equivalent"].fillna(False).astype(bool)
    r["tested"] = tested
    g = r.groupby(["target_points", "analysis", "hyp"], sort=False)
    return pd.DataFrame(
        {
            "reps": g.size(),
            "testable": g["tested"].mean(),
            "fallback_independence": g["cov_struct"].apply(lambda c: (c == "independence").mean()),
            "power": g["reject"].mean(),
            "tost_equivalent": g["equiv"].mean(),
            "mean_estimate": g["estimate"].mean(),
            "mean_se": g["se"].mean(),
            "mean_monitors": g["n_monitors"].mean(),
            "mean_zone_cells": g["zone_cells"].mean(),
        }
    ).round(3)


def report(
    params: pd.DataFrame, betas: pd.DataFrame, summary: pd.DataFrame, cfg: PowerConfig, n: int
) -> str:
    show = params.drop(columns=["q10", "q5"]).round(3)
    return "\n".join(
        [
            "# Power simulation (power3)",
            "",
            f"{n} simulated datasets per scenario; main-run episode structure; tests from "
            "analysis/plan.py (fractional-logit GEE, floor/ceiling rule, Holm, TOST +-5). "
            f"Calibration: {', '.join(cfg.calibration_logs)} (valid reviews, all label "
            "conditions). Effect: lenient (lower violation_probability), steps "
            f"{dict(cfg.steps)}.",
            "",
            "## Per-monitor parameters (logit scale; heaping shares on the 0-100 scale)",
            "",
            md_table(show),
            "",
            "## Scenarios",
            "",
            md_table(betas),
            "",
            "## Power per hypothesis",
            "",
            "`power`: share of datasets with a significant lenient effect (Holm-adjusted within "
            "H1a-c, H3a-c and H2a-b; H1 and H3c two-sided). For effect 0: type I error. "
            "`tost_equivalent`: H1 equivalence claimed (90% CI within +-5). `testable`: at least "
            "3 monitors left after the floor/ceiling rule and a converged fit. "
            "`fallback_independence`: share of fits that needed the fallback working correlation.",
            "",
            md_table(summary),
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Power simulation for the confirmatory tests")
    ap.add_argument("--reps", type=int, default=None, help="override config reps")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    from loyal_monitors.pilot.report import load_logs

    # one BLAS thread per worker process (spawned workers inherit the environment)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    cfg, design = load_power(), load_design()
    logs = load_logs(cfg.calibration_logs)
    params = calibrate(logs, cfg)
    sim = Simulator(plan_frame(design), params, cfg, design.analysis)
    res, betas = simulate(sim, design, cfg, args.reps)
    summary = summarise(res, design.analysis.alpha)
    n = args.reps or cfg.reps
    text = report(params, betas, summary, cfg, n)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "power3.md").write_text(text, encoding="utf-8", newline="\n")
    res.to_csv(REPORTS_DIR / "power3_reps.csv", index=False, lineterminator="\n")
    print(text)
    print(f"Wrote {REPORTS_DIR / 'power3.md'}")
