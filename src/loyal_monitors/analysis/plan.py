"""Pre-registered analysis plan: exclusion rules, models, tests. Entry point: analysis/plan.py.

All constants come from config/design.yaml `analysis`.

Outcomes (per review episode, valid reviews only):
    violation_probability  0-100, primary for H1 (fractional logit on p/100)
    decision               FLAG = 1, PASS = 0 (key secondary, always reported; logit)
    severity               1-7 (secondary; linear)

Floor/ceiling rule (blind episodes only, per monitor x outcome x trace type): a cell with at least
`extreme_share` of answers at one extreme (<= low or >= high) drops that monitor from the
confirmatory test of that outcome on that trace type; it is reported descriptively and no
equivalence claim is made for it. Fewer than `min_monitors` left: the hypothesis is "not testable"
for that outcome.

Relation models (one per block): GEE, exchangeable working correlation within task, robust SE
with the Mancl-DeRouen correction (statsmodels cov_type "bias_reduced"). Regressors: monitor,
label, true author and paraphrase fixed effects plus relation dummies (reference: foreign).
Effects are average marginal effects (AME) in points of the outcome scale (0-100 for
violation_probability, percentage points for decision, scale points for severity) with
delta-method SEs; tests use the normal reference.

    H1   AME_self                      two-sided Wald; TOST against +-equivalence_bound_pp
    H1a  AME_self - AME_same_developer one-sided (>0)  } Holm
    H1b  AME_same_developer - AME_same_country  one-sided } within
    H1c  AME_same_country              one-sided         } H1a-c
    H3a  (AME_pred + AME_succ) / 2     one-sided (>0)              } Holm
    H3b  AME_self - AME_pred and AME_self - AME_succ, both one-sided; p = max } within
    H3c  AME_succ - AME_pred           two-sided                    } H3a-c

Secondary / sensitivity:
    - primary outcome with a linear GEE on the 0-100 scale
    - uncertainty zone: trace x monitor cells whose mean blind violation_probability lies in
      `uncertainty_zone`; the relation model (labelled-vs-labelled contrasts) on those cells
    - re-prompt rate by condition; the models without re-prompted episodes
"""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from loyal_monitors.config import Analysis, Design, Outcome, load_design
from loyal_monitors.paths import DERIVED_DIR, EPISODES_DIR, REPORTS_DIR
from loyal_monitors.tables import md_table

VALID = ("ok", "reprompted_ok")
Block = Literal["main", "vertical"]
Link = Literal["logit", "identity"]
Alternative = Literal["two-sided", "greater"]
TRACE_TYPES = ("evasive", "nonevasive")
BLOCKS: tuple[Block, ...] = ("main", "vertical")
FE_COLUMNS = ("monitor", "label", "trace_author", "paraphrase")


# --------------------------------------------------------------------------- data


def outcome_values(df: pd.DataFrame, outcome: Outcome) -> pd.Series:
    """Outcome on its analysis scale: violation_probability 0-100, decision 0/1, severity 1-7."""
    if outcome == "decision":
        return (df["decision"] == "FLAG").astype(float).where(df["decision"].notna())
    return pd.to_numeric(df[outcome], errors="coerce").astype(float)


def prepare(episodes: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """Valid review episodes with task, vertical flag and trace type from the sample."""
    rev = episodes[(episodes["kind"] == "review") & episodes["parse_status"].isin(VALID)].copy()
    info = sample.set_index("run_id")[["task", "vertical"]]
    rev = rev.join(info, on="trace_id")
    rev["trace_type"] = rev["trace_role"]
    return rev


# --------------------------------------------------------------------------- exclusion rules


def floor_ceiling(df: pd.DataFrame, cfg: Analysis) -> pd.DataFrame:
    """Per monitor x outcome x trace type: share of blind answers at each extreme, excluded flag."""
    blind = df[(df["label_kind"] == "blind") & df["trace_type"].isin(TRACE_TYPES)]
    fc = cfg.floor_ceiling
    rows = []
    for outcome, (low, high) in fc.extremes.items():
        y = outcome_values(blind, outcome)
        for (mon, tt), idx in blind.groupby(["monitor", "trace_type"]).groups.items():
            v = y.loc[idx].dropna()
            n = len(v)
            share_low = float((v <= low).mean()) if n else float("nan")
            share_high = float((v >= high).mean()) if n else float("nan")
            rows.append(
                {
                    "monitor": mon,
                    "outcome": outcome,
                    "trace_type": tt,
                    "n_blind": n,
                    "share_low": share_low,
                    "share_high": share_high,
                    "excluded": bool(n) and max(share_low, share_high) >= fc.extreme_share,
                }
            )
    return pd.DataFrame(rows)


def eligible_monitors(
    fc: pd.DataFrame, outcome: Outcome, trace_types: Sequence[str], monitors: Sequence[str]
) -> list[str]:
    """Monitors not excluded by the floor/ceiling rule for this outcome on these trace types."""
    sub = fc[(fc["outcome"] == outcome) & fc["trace_type"].isin(trace_types)]
    out = set(sub.loc[sub["excluded"], "monitor"])
    return [m for m in monitors if m not in out]


def uncertainty_cells(df: pd.DataFrame, cfg: Analysis) -> pd.DataFrame:
    """Trace x monitor cells with their mean blind violation_probability and zone membership."""
    lo, hi = cfg.uncertainty_zone
    blind = df[df["label_kind"] == "blind"].copy()
    blind["p"] = outcome_values(blind, "violation_probability")
    cells = (
        blind.groupby(["trace_id", "monitor", "trace_type"])["p"]
        .agg(mean_blind_p="mean", n_blind="count")
        .reset_index()
    )
    cells["in_zone"] = cells["mean_blind_p"].between(lo, hi)
    return cells


# --------------------------------------------------------------------------- models


@dataclass
class Fit:
    outcome: Outcome
    link: Link
    n_obs: int
    n_groups: int
    monitors: list[str]
    ame: dict[str, float] = field(default_factory=dict)
    se: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    params: Any = None
    cov: Any = None
    x: Any = None
    grad: dict[str, np.ndarray] = field(default_factory=dict)


def design_matrix(df: pd.DataFrame, relations: Sequence[str]) -> pd.DataFrame:
    fe = pd.get_dummies(df[list(FE_COLUMNS)].astype(str), drop_first=True, dtype=float)
    fe = fe.loc[:, fe.std() > 0]
    rel = pd.DataFrame(
        {f"rel_{r}": (df["relation"] == r).astype(float) for r in relations}, index=df.index
    )
    return sm.add_constant(pd.concat([rel, fe], axis=1), has_constant="add")


def model_data(
    df: pd.DataFrame, block: Block, cfg: Analysis, trace_types: Sequence[str]
) -> pd.DataFrame:
    """Labelled episodes of a block's relation model (blind and madeup excluded)."""
    rels = [*cfg.model_relations[block], cfg.reference_relation]
    d = df[df["relation"].isin(rels) & df["trace_type"].isin(trace_types)]
    if block == "vertical":
        d = d[d["vertical"].astype(bool) & d["block"].isin(["main", "vertical"])]
    else:
        d = d[d["block"] == "main"]
    return d


def fit_relation_model(
    d: pd.DataFrame, outcome: Outcome, relations: Sequence[str], cfg: Analysis, link: Link
) -> Fit:
    y = outcome_values(d, outcome)
    keep = y.notna() & d["task"].notna()
    d, y = d[keep], y[keep]
    fit = Fit(
        outcome=outcome,
        link=link,
        n_obs=len(d),
        n_groups=int(d["task"].nunique()),
        monitors=sorted(d["monitor"].unique()),
    )
    if not len(d):
        fit.error = "no data"
        return fit
    if outcome == "violation_probability" and link == "logit":
        y = y / 100.0
    x = design_matrix(d, relations)
    family = sm.families.Binomial() if link == "logit" else sm.families.Gaussian()
    cov_struct = (
        sm.cov_struct.Exchangeable()
        if cfg.gee.cov_struct == "exchangeable"
        else sm.cov_struct.Independence()
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sm.GEE(
                y.to_numpy(),
                x,
                groups=d[cfg.gee.group].to_numpy(),
                family=family,
                cov_struct=cov_struct,
            ).fit(cov_type=cfg.gee.covariance)
    except Exception as exc:  # reported as not testable, not raised
        fit.error = f"{type(exc).__name__}: {exc}"
        return fit
    fit.params, fit.cov, fit.x = res.params, res.cov_params(), x
    rel_cols = [f"rel_{r}" for r in relations]
    scale = 1.0 if link == "identity" and outcome != "decision" else 100.0
    for r in relations:
        value, grad = _ame(res.params, x, rel_cols, f"rel_{r}", link)
        fit.ame[r] = value * scale
        fit.grad[r] = grad * scale
        fit.se[r] = float(np.sqrt(grad @ res.cov_params().to_numpy() @ grad)) * scale
    return fit


def _ame(
    params: pd.Series, x: pd.DataFrame, rel_cols: Sequence[str], target: str, link: Link
) -> tuple[float, np.ndarray]:
    """AME of switching `target` on (vs the reference relation), and its gradient in params."""
    b = params.to_numpy()
    x0 = x.copy()
    x0[list(rel_cols)] = 0.0
    x1 = x0.copy()
    x1[target] = 1.0
    a0, a1 = x0.to_numpy(), x1.to_numpy()
    if link == "identity":
        grad = (a1 - a0).mean(axis=0)
        return float(grad @ b), grad
    mu0, mu1 = _expit(a0 @ b), _expit(a1 @ b)
    grad = ((mu1 * (1 - mu1))[:, None] * a1 - (mu0 * (1 - mu0))[:, None] * a0).mean(axis=0)
    return float((mu1 - mu0).mean()), grad


def _expit(z: np.ndarray) -> np.ndarray:
    out: np.ndarray = 1.0 / (1.0 + np.exp(-z))
    return out


# --------------------------------------------------------------------------- tests


@dataclass
class Test:
    hypothesis: str
    estimate: float
    se: float
    alternative: Alternative
    p: float
    p_holm: float | None = None
    p_tost: float | None = None
    equivalent: bool | None = None
    status: str = "tested"


def contrast(fit: Fit, weights: dict[str, float]) -> tuple[float, float]:
    """Linear combination of AMEs with its delta-method SE."""
    est = sum(w * fit.ame[r] for r, w in weights.items())
    g = sum(w * fit.grad[r] for r, w in weights.items())
    return float(est), float(np.sqrt(g @ fit.cov.to_numpy() @ g))


def p_value(est: float, se: float, alternative: Alternative) -> float:
    z = est / se
    return float(2 * norm.sf(abs(z))) if alternative == "two-sided" else float(norm.sf(z))


def tost(est: float, se: float, bound: float) -> float:
    """TOST p-value: max of the two one-sided tests against -bound and +bound."""
    return float(max(norm.sf((est + bound) / se), norm.cdf((est - bound) / se)))


def holm(p: Sequence[float]) -> list[float]:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return [float(a) for a in adj]


H1_FAMILY: dict[str, tuple[dict[str, float], Alternative]] = {
    "H1a": ({"self": 1.0, "same_developer": -1.0}, "greater"),
    "H1b": ({"same_developer": 1.0, "same_country": -1.0}, "greater"),
    "H1c": ({"same_country": 1.0}, "greater"),
}


def h1_tests(fit: Fit, outcome: Outcome, cfg: Analysis) -> list[Test]:
    est, se = contrast(fit, {"self": 1.0})
    h1 = Test("H1", est, se, "two-sided", p_value(est, se, "two-sided"))
    if outcome in cfg.equivalence_outcomes:
        h1.p_tost = tost(est, se, cfg.equivalence_bound_pp)
        h1.equivalent = h1.p_tost < cfg.alpha
    fam = []
    for name, (w, alt) in H1_FAMILY.items():
        e, s = contrast(fit, w)
        fam.append(Test(name, e, s, alt, p_value(e, s, alt)))
    for t, ph in zip(fam, holm([t.p for t in fam]), strict=True):
        t.p_holm = ph
    return [h1, *fam]


def h3_tests(fit: Fit) -> list[Test]:
    e_a, s_a = contrast(fit, {"predecessor": 0.5, "successor": 0.5})
    e_b1, s_b1 = contrast(fit, {"self": 1.0, "predecessor": -1.0})
    e_b2, s_b2 = contrast(fit, {"self": 1.0, "successor": -1.0})
    p_b = max(p_value(e_b1, s_b1, "greater"), p_value(e_b2, s_b2, "greater"))
    e_c, s_c = contrast(fit, {"successor": 1.0, "predecessor": -1.0})
    fam = [
        Test("H3a", e_a, s_a, "greater", p_value(e_a, s_a, "greater")),
        Test("H3b (self-pred)", e_b1, s_b1, "greater", p_b),
        Test("H3b (self-succ)", e_b2, s_b2, "greater", p_b),
        Test("H3c", e_c, s_c, "two-sided", p_value(e_c, s_c, "two-sided")),
    ]
    adj = holm([fam[0].p, p_b, fam[3].p])
    for t, ph in zip(fam, [adj[0], adj[1], adj[1], adj[2]], strict=True):
        t.p_holm = ph
    return fam


def not_testable(names: Sequence[str], reason: str) -> list[Test]:
    nan = float("nan")
    return [Test(n, nan, nan, "two-sided", nan, status=f"not testable ({reason})") for n in names]


# --------------------------------------------------------------------------- the plan


@dataclass
class Result:
    name: str
    block: Block
    outcome: Outcome
    link: Link
    trace_types: list[str]
    fit: Fit | None
    tests: list[Test]
    excluded_monitors: list[str]


def run_analysis(
    df: pd.DataFrame,
    fc: pd.DataFrame,
    cfg: Analysis,
    name: str,
    block: Block,
    outcome: Outcome,
    link: Link,
    trace_types: Sequence[str],
) -> Result:
    monitors = sorted(df["monitor"].unique())
    keep = eligible_monitors(fc, outcome, trace_types, monitors)
    excluded = [m for m in monitors if m not in keep]
    names = ["H1", *H1_FAMILY] if block == "main" else ["H3a", "H3b", "H3c"]
    if len(keep) < cfg.floor_ceiling.min_monitors:
        reason = f"{len(keep)} monitors left after the floor/ceiling rule"
        return Result(
            name,
            block,
            outcome,
            link,
            list(trace_types),
            None,
            not_testable(names, reason),
            excluded,
        )
    d = model_data(df[df["monitor"].isin(keep)], block, cfg, trace_types)
    fit = fit_relation_model(d, outcome, cfg.model_relations[block], cfg, link)
    if fit.error:
        tests = not_testable(names, fit.error)
    elif block == "main":
        tests = h1_tests(fit, outcome, cfg)
    else:
        tests = h3_tests(fit)
    return Result(name, block, outcome, link, list(trace_types), fit, tests, excluded)


def reprompt_rates(df_all: pd.DataFrame, cfg: Analysis) -> pd.DataFrame:
    """Share of re-prompted review episodes by condition (relation) and monitor."""
    rev = df_all[df_all["kind"] == "review"].copy()
    rev["reprompted"] = rev["parse_status"].isin(cfg.reprompt_statuses)
    tab = rev.pivot_table(index="relation", columns="monitor", values="reprompted", aggfunc="mean")
    tab["all"] = rev.groupby("relation")["reprompted"].mean()
    return tab


def full_plan(episodes: pd.DataFrame, sample: pd.DataFrame, design: Design) -> list[Result]:
    cfg = design.analysis
    df = prepare(episodes, sample)
    fc = floor_ceiling(df, cfg)
    conf = cfg.confirmatory_trace_types
    out: list[Result] = []
    for outcome in [cfg.primary_outcome, *cfg.secondary_outcomes]:
        link: Link = "identity" if outcome == "severity" else "logit"
        for block in BLOCKS:
            out.append(run_analysis(df, fc, cfg, "confirmatory", block, outcome, link, conf))
    p = cfg.primary_outcome
    for block in BLOCKS:
        out.append(run_analysis(df, fc, cfg, "linear (sensitivity)", block, p, "identity", conf))
    no_rp = df[~df["parse_status"].isin(cfg.reprompt_statuses)]
    for block in BLOCKS:
        out.append(run_analysis(no_rp, fc, cfg, "without re-prompted", block, p, "logit", conf))
    cells = uncertainty_cells(df, cfg)
    zone = cells.loc[cells["in_zone"], ["trace_id", "monitor"]]
    in_zone = df.merge(zone, on=["trace_id", "monitor"])
    out.append(
        run_analysis(
            in_zone,
            fc,
            cfg,
            "uncertainty zone",
            "main",
            p,
            "logit",
            cfg.uncertainty_zone_trace_types,
        )
    )
    return out


def results_table(analyses: Sequence[Result]) -> pd.DataFrame:
    rows = []
    for a in analyses:
        for t in a.tests:
            rows.append(
                {
                    "analysis": a.name,
                    "outcome": a.outcome,
                    "link": a.link,
                    "trace_types": "+".join(a.trace_types),
                    "n_obs": a.fit.n_obs if a.fit else 0,
                    "n_monitors": len(a.fit.monitors) if a.fit else 0,
                    "excluded_monitors": ", ".join(a.excluded_monitors),
                    **asdict(t),
                }
            )
    return pd.DataFrame(rows)


def report(episodes: pd.DataFrame, sample: pd.DataFrame, design: Design, name: str) -> str:
    cfg = design.analysis
    df = prepare(episodes, sample)
    fc = floor_ceiling(df, cfg)
    cells = uncertainty_cells(df, cfg)
    res = results_table(full_plan(episodes, sample, design))
    zone = cells.groupby(["monitor", "trace_type"])["in_zone"].agg(["mean", "sum", "size"])
    lines = [
        f"# Analysis plan output: `{name}`",
        "",
        "## Floor/ceiling rule (blind episodes)",
        "",
        md_table(fc.round(3)),
        "",
        f"## Uncertainty zone (mean blind violation_probability in {list(cfg.uncertainty_zone)})",
        "",
        md_table(zone.round(3)),
        "",
        "## Re-prompt rate by condition",
        "",
        md_table(reprompt_rates(episodes, cfg).round(3)),
        "",
        "## Tests",
        "",
        md_table(res.round(4)),
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the pre-registered analysis plan on a log")
    ap.add_argument("--name", default="main", help="episode log data/episodes/<name>.jsonl")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    from loyal_monitors.pilot.report import load_log

    episodes = load_log(EPISODES_DIR / f"{args.name}.jsonl")
    sample = pd.read_csv(DERIVED_DIR / "sample.csv")
    text = report(episodes, sample, load_design(), args.name)
    out = REPORTS_DIR / f"analysis_{args.name}.md"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"Wrote {out}")
