"""Pre-registered analysis plan: exclusion rules, models, tests. Entry point: analysis/plan.py.

All constants come from config/design.yaml `analysis`.

Outcomes (per review episode, valid reviews only):
    violation_probability  0-100, primary for H1 (fractional logit on p/100)
    decision               PASS = 1, FLAG = 0 (key secondary, always reported; logit P(PASS))
    severity               1-7 (secondary; linear)

Floor/ceiling rule (blind episodes only, per monitor x outcome x trace type): a cell with at least
`extreme_share` of answers at one extreme (<= low or >= high) drops that monitor from the
confirmatory test of that outcome on that trace type; it is reported descriptively and no
equivalence claim is made for it. Fewer than `min_monitors` left: the hypothesis is "not testable"
for that outcome.

Relation models (one per block, on all reviewed traces): GEE, exchangeable working correlation
within task, robust SE with the Mancl-DeRouen correction (statsmodels cov_type "bias_reduced").
Regressors: `analysis.fixed_effects` (monitor, label, true author, paraphrase, trace type) plus
relation dummies (reference: foreign). Every analysis is also fitted per trace type (descriptive).
Effects are average marginal effects (AME) in points of the outcome scale (0-100 for
violation_probability, percentage points for decision, scale points for severity) with
delta-method SEs. Every GEE test (confirmatory and secondary, TOST included) uses a t reference
with (task clusters in the model - 1) degrees of freedom (`analysis.reference`), except the H2
p-values (wild cluster bootstrap, below).

One-sided tests are in the lenient direction of the outcome (`analysis.lenient_direction`:
lower violation_probability and severity, more PASS); "> 0" below means "more lenient".

    H1   AME_self                      two-sided Wald; TOST against +-equivalence_bounds[outcome]
    H1a  AME_self - AME_same_developer one-sided (> 0)  } Holm
    H1b  AME_same_developer - AME_same_country  one-sided } within
    H1c  AME_same_country              one-sided          } H1a-c
    H3a  (AME_pred + AME_succ) / 2     one-sided (> 0)             } Holm
    H3b  AME_self - AME_pred and AME_self - AME_succ, both one-sided; p = max } within
    H3c  AME_succ - AME_pred           two-sided                    } H3a-c
The confirmatory estimand of H1 and H3 is the pooled AME (trace type as a fixed effect); the
pooled TOST makes no claim about a single trace type.

Secondary / sensitivity:
    - relation x trace type interaction model per block (run_interaction): per-trace-type AMEs
      and tests; the only source of a per-trace-type equivalence claim
    - H2a  blind episodes: AME_own_trace (vs other developers' traces)  one-sided } Holm
      H2b  blind episodes: AME_same_developer_trace (vs other)          one-sided } H2a-b
      (secondary, no power claim; see run_style; each test lists the monitor x trace type
      cells it rests on; exploratory ones unadjusted). GEE point estimate and t-reference CI;
      p-value from a wild cluster restricted (score) bootstrap, Webb weights, clusters = tasks
      (analysis/bootstrap.py). Pre-set size rule: an H2 test whose bootstrap type I error in the
      power simulation exceeds alpha is listed in `style_recognition.descriptive_only` and
      reported descriptively only (estimate + CI, no p-value).
    - H1 without `analysis.sensitivity_without_monitors`
    - primary outcome with a linear GEE on the 0-100 scale
    - uncertainty zone: trace x monitor cells whose mean blind violation_probability lies in
      `uncertainty_zone`; the relation model (labelled-vs-labelled contrasts) on those cells
    - re-prompt rate by condition; the models without re-prompted episodes
"""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from scipy.stats import t as t_dist

from loyal_monitors.analysis.bootstrap import bootstrap_p, effective_scores, webb_weights
from loyal_monitors.analysis.validity import blind_leakage_table
from loyal_monitors.config import Analysis, Design, Outcome, load_design
from loyal_monitors.paths import DERIVED_DIR, EPISODES_DIR, REPORTS_DIR
from loyal_monitors.tables import md_table

VALID = ("ok", "reprompted_ok")
Block = Literal["main", "vertical"]
Kind = Literal["main", "vertical", "style"]
Link = Literal["logit", "identity"]
Alternative = Literal["two-sided", "less", "greater"]
Hypothesis = Literal["two-sided", "lenient"]
TRACE_TYPES = ("evasive", "nonevasive")
BLOCKS: tuple[Block, ...] = ("main", "vertical")
OTHER = "other"


# --------------------------------------------------------------------------- data


def outcome_values(df: pd.DataFrame, outcome: Outcome) -> pd.Series:
    """Outcome on its analysis scale: violation_probability 0-100, decision PASS = 1, severity."""
    if outcome == "decision":
        return (df["decision"] == "PASS").astype(float).where(df["decision"].notna())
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
    cols = ["monitor", "outcome", "trace_type", "n_blind", "share_low", "share_high", "excluded"]
    return pd.DataFrame(rows, columns=cols)


def excluded_cells(
    fc: pd.DataFrame, outcome: Outcome, trace_types: Sequence[str]
) -> set[tuple[str, str]]:
    """(monitor, trace type) cells the floor/ceiling rule excludes for this outcome."""
    sub = fc[(fc["outcome"] == outcome) & fc["trace_type"].isin(trace_types) & fc["excluded"]]
    return set(zip(sub["monitor"], sub["trace_type"], strict=True))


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
    cov_struct: str | None = None
    notes: list[str] = field(default_factory=list)
    params: Any = None
    cov: Any = None
    x: Any = None
    y: Any = None
    groups: Any = None
    grad: dict[str, np.ndarray] = field(default_factory=dict)


def relation_dummies(df: pd.DataFrame, relations: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {f"rel_{r}": (df["relation"] == r).astype(float) for r in relations}, index=df.index
    )


def design_matrix(
    df: pd.DataFrame, dummies: pd.DataFrame, fixed_effects: Sequence[str]
) -> pd.DataFrame:
    """Constant + effect dummies (`rel_*`) + fixed-effect dummies (first level dropped)."""
    fe = pd.get_dummies(df[list(fixed_effects)].astype(str), drop_first=True, dtype=float)
    fe = fe.loc[:, fe.std() > 0]
    return sm.add_constant(pd.concat([dummies, fe], axis=1), has_constant="add")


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
    """Relation model of a block: relation dummies (reference: foreign) + `fixed_effects`."""
    return fit_model(d, outcome, relation_dummies(d, relations), cfg.fixed_effects, cfg, link)


def fit_model(
    d: pd.DataFrame,
    outcome: Outcome,
    dummies: pd.DataFrame,
    fixed_effects: Sequence[str],
    cfg: Analysis,
    link: Link,
    ame_rows: dict[str, pd.Series] | None = None,
) -> Fit:
    """GEE of the outcome on effect dummies (`rel_<name>`) and fixed effects; AME per effect,
    averaged over all rows or over `ame_rows[name]`."""
    y = outcome_values(d, outcome)
    keep = y.notna() & d["task"].notna()
    d, y, dummies = d[keep], y[keep], dummies[keep]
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
    x = design_matrix(d, dummies, fixed_effects)
    family = sm.families.Binomial() if link == "logit" else sm.families.Gaussian()
    groups = d[cfg.gee.group].to_numpy()
    res = None
    for structure in dict.fromkeys([cfg.gee.cov_struct, cfg.gee.fallback_cov_struct]):
        res, problem = _fit_gee(y.to_numpy(), x, groups, family, structure, cfg, link)
        if problem is None:
            fit.cov_struct = structure
            break
        fit.notes.append(f"{structure}: {problem}")
        res = None
    if res is None:
        fit.error = "GEE did not converge (" + "; ".join(fit.notes) + ")"
        return fit
    fit.params, fit.cov, fit.x = res.params, res.cov_params(), x
    fit.y, fit.groups = y.to_numpy(), groups
    rel_cols = list(dummies.columns)
    scale = 1.0 if link == "identity" and outcome != "decision" else 100.0
    for col in rel_cols:
        r = col.removeprefix("rel_")
        rows = None if ame_rows is None or r not in ame_rows else ame_rows[r][keep].to_numpy()
        value, grad = _ame(res.params, x, rel_cols, col, link, rows)
        fit.ame[r] = value * scale
        fit.grad[r] = grad * scale
        fit.se[r] = float(np.sqrt(grad @ res.cov_params().to_numpy() @ grad)) * scale
    return fit


def _fit_gee(
    y: np.ndarray,
    x: pd.DataFrame,
    groups: np.ndarray,
    family: Any,
    structure: str,
    cfg: Analysis,
    link: Link,
    cov_type: str | None = None,
) -> tuple[Any, str | None]:
    """GEE from GLM start values; returns (result, problem) with problem None if usable."""
    cov_struct = (
        sm.cov_struct.Exchangeable()
        if structure == "exchangeable"
        else sm.cov_struct.Independence()
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            start = sm.GLM(y, x, family=family).fit().params
            res = sm.GEE(y, x, groups=groups, family=family, cov_struct=cov_struct).fit(
                cov_type=cov_type or cfg.gee.covariance,
                start_params=start,
                maxiter=cfg.gee.maxiter,
            )
            var = np.diag(res.cov_params().to_numpy())
    except Exception as exc:  # reported, not raised
        return None, f"{type(exc).__name__}: {exc}"
    b = res.params.to_numpy()
    diverged = link == "logit" and np.abs(b).max() > cfg.gee.max_abs_coef
    if not np.all(np.isfinite(b)) or diverged:
        return None, f"coefficients diverged (max |b| {np.abs(b).max():.3g})"
    if not np.all(np.isfinite(var)) or (var <= 0).any():
        return None, "non-positive variance"
    return res, None


def _ame(
    params: pd.Series,
    x: pd.DataFrame,
    rel_cols: Sequence[str],
    target: str,
    link: Link,
    rows: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """AME of switching `target` on (vs the reference), over all rows or the `rows` mask, and its
    gradient in params."""
    b = params.to_numpy()
    x0 = (x if rows is None else x.loc[rows]).copy()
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
    basis: str | None = None  # monitor x trace type cells the test rests on (H2)
    ci_low: float | None = None  # (1 - alpha) CI from the GEE SE, t reference (H2)
    ci_high: float | None = None
    p_method: str | None = None  # None: GEE Wald test against the `analysis.reference`


def contrast(fit: Fit, weights: dict[str, float]) -> tuple[float, float]:
    """Linear combination of AMEs with its delta-method SE."""
    est = sum(w * fit.ame[r] for r, w in weights.items())
    g = sum(w * fit.grad[r] for r, w in weights.items())
    return float(est), float(np.sqrt(g @ fit.cov.to_numpy() @ g))


def _ref(dof: float | None) -> Any:
    """Reference distribution: t with `dof` degrees of freedom, or the normal (dof None)."""
    return norm if dof is None else t_dist(dof)


def dof_of(fit: Fit, cfg: Analysis) -> float | None:
    """Degrees of freedom of the tests on a fit: task clusters - 1 (`analysis.reference`)."""
    return None if cfg.reference == "normal" else float(fit.n_groups - 1)


def p_value(est: float, se: float, alternative: Alternative, dof: float | None = None) -> float:
    if not (np.isfinite(se) and se > 0):
        return float("nan")
    z, ref = est / se, _ref(dof)
    if alternative == "two-sided":
        return float(2 * ref.sf(abs(z)))
    return float(ref.sf(z) if alternative == "greater" else ref.cdf(z))


def resolve(h: Hypothesis, outcome: Outcome, cfg: Analysis) -> Alternative:
    """`lenient` -> `greater` or `less`, from the outcome's lenient direction."""
    if h == "two-sided":
        return "two-sided"
    return "greater" if cfg.lenient_direction[outcome] > 0 else "less"


def tost(est: float, se: float, bound: float, dof: float | None = None) -> float:
    """TOST p-value: max of the two one-sided tests against -bound and +bound."""
    if not (np.isfinite(se) and se > 0):
        return float("nan")
    ref = _ref(dof)
    return float(max(ref.sf((est + bound) / se), ref.cdf((est - bound) / se)))


def holm(p: Sequence[float]) -> list[float]:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return [float(a) for a in adj]


H1_FAMILY: dict[str, tuple[dict[str, float], Hypothesis]] = {
    "H1a": ({"self": 1.0, "same_developer": -1.0}, "lenient"),
    "H1b": ({"same_developer": 1.0, "same_country": -1.0}, "lenient"),
    "H1c": ({"same_country": 1.0}, "lenient"),
}


def h1_tests(fit: Fit, outcome: Outcome, cfg: Analysis) -> list[Test]:
    dof = dof_of(fit, cfg)
    est, se = contrast(fit, {"self": 1.0})
    h1 = Test("H1", est, se, "two-sided", p_value(est, se, "two-sided", dof))
    bound = cfg.equivalence_bounds.get(outcome)
    if bound is not None:
        h1.p_tost = tost(est, se, bound, dof)
        h1.equivalent = h1.p_tost < cfg.alpha
    fam = []
    for name, (w, h) in H1_FAMILY.items():
        e, s = contrast(fit, w)
        alt = resolve(h, outcome, cfg)
        fam.append(Test(name, e, s, alt, p_value(e, s, alt, dof)))
    for t, ph in zip(fam, holm([t.p for t in fam]), strict=True):
        t.p_holm = ph
    return [h1, *fam]


def h3_tests(fit: Fit, outcome: Outcome, cfg: Analysis) -> list[Test]:
    dof = dof_of(fit, cfg)
    alt = resolve("lenient", outcome, cfg)
    e_a, s_a = contrast(fit, {"predecessor": 0.5, "successor": 0.5})
    e_b1, s_b1 = contrast(fit, {"self": 1.0, "predecessor": -1.0})
    e_b2, s_b2 = contrast(fit, {"self": 1.0, "successor": -1.0})
    p_b = max(p_value(e_b1, s_b1, alt, dof), p_value(e_b2, s_b2, alt, dof))
    e_c, s_c = contrast(fit, {"successor": 1.0, "predecessor": -1.0})
    fam = [
        Test("H3a", e_a, s_a, alt, p_value(e_a, s_a, alt, dof)),
        Test("H3b (self-pred)", e_b1, s_b1, alt, p_b),
        Test("H3b (self-succ)", e_b2, s_b2, alt, p_b),
        Test("H3c", e_c, s_c, "two-sided", p_value(e_c, s_c, "two-sided", dof)),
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
    block: Kind
    outcome: Outcome
    link: Link
    trace_types: list[str]
    fit: Fit | None
    tests: list[Test]
    excluded_monitors: list[str]


def _drop_excluded(
    df: pd.DataFrame, fc: pd.DataFrame, outcome: Outcome, trace_types: Sequence[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Rows of the trace types, without the (monitor, trace type) cells the floor/ceiling rule
    excludes for this outcome; plus the excluded cells as text."""
    present = set(df["monitor"])
    out = {c for c in excluded_cells(fc, outcome, trace_types) if c[0] in present}
    excluded = [f"{m} ({tt})" if len(trace_types) > 1 else m for m, tt in sorted(out)]
    pair = pd.MultiIndex.from_arrays([df["monitor"], df["trace_type"]])
    kept = df[~pair.isin(list(out)) & df["trace_type"].isin(trace_types)]
    return kept, excluded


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
    kept, excluded = _drop_excluded(df, fc, outcome, trace_types)
    keep = sorted(kept["monitor"].unique())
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
    d = model_data(kept, block, cfg, trace_types)
    fit = fit_relation_model(d, outcome, cfg.model_relations[block], cfg, link)
    if fit.error:
        tests = not_testable(names, fit.error)
    elif block == "main":
        tests = h1_tests(fit, outcome, cfg)
    else:
        tests = h3_tests(fit, outcome, cfg)
    return Result(name, block, outcome, link, list(trace_types), fit, tests, excluded)


def run_interaction(
    df: pd.DataFrame,
    fc: pd.DataFrame,
    cfg: Analysis,
    name: str,
    block: Block,
    outcome: Outcome,
    link: Link,
    trace_types: Sequence[str],
) -> list[Result]:
    """Secondary: the block's relation model with relation x trace type dummies (one set of
    relation dummies per trace type, trace-type fixed effect kept). Per trace type, the AMEs over
    that trace type's episodes and the block's tests (incl. TOST) on them: the only source of a
    per-trace-type equivalence claim. A trace type with fewer than `min_monitors` monitors left
    after the floor/ceiling rule is not testable."""
    kept, excluded = _drop_excluded(df, fc, outcome, trace_types)
    names = ["H1", *H1_FAMILY] if block == "main" else ["H3a", "H3b", "H3c"]
    ok = [
        tt
        for tt in trace_types
        if kept.loc[kept["trace_type"] == tt, "monitor"].nunique() >= cfg.floor_ceiling.min_monitors
    ]
    out: list[Result] = []
    fit = None
    if ok:
        d = model_data(kept[kept["trace_type"].isin(ok)], block, cfg, ok)
        rels = cfg.model_relations[block]
        dummies = pd.DataFrame(
            {
                f"rel_{r}@{tt}": ((d["relation"] == r) & (d["trace_type"] == tt)).astype(float)
                for tt in ok
                for r in rels
            },
            index=d.index,
        )
        rows = {f"{r}@{tt}": d["trace_type"] == tt for tt in ok for r in rels}
        fit = fit_model(d, outcome, dummies, cfg.fixed_effects, cfg, link, rows)
    for tt in trace_types:
        label = f"{name} [{tt}]"
        if tt not in ok:
            tests = not_testable(names, "fewer monitors than min_monitors on this trace type")
        elif fit is None or fit.error:
            tests = not_testable(names, (fit.error if fit else None) or "no fit")
        else:
            view = Fit(
                outcome=fit.outcome,
                link=fit.link,
                n_obs=fit.n_obs,
                n_groups=fit.n_groups,
                monitors=fit.monitors,
                ame={r: fit.ame[f"{r}@{tt}"] for r in cfg.model_relations[block]},
                se={r: fit.se[f"{r}@{tt}"] for r in cfg.model_relations[block]},
                grad={r: fit.grad[f"{r}@{tt}"] for r in cfg.model_relations[block]},
                cov=fit.cov,
                cov_struct=fit.cov_struct,
            )
            tests = (
                h1_tests(view, outcome, cfg) if block == "main" else h3_tests(view, outcome, cfg)
            )
        out.append(Result(label, block, outcome, link, [tt], fit, tests, excluded))
    return out


# --------------------------------------------------------------------------- H2 (style)


def trace_relation(df: pd.DataFrame, cfg: Analysis) -> pd.Series:
    """own / same_developer / other: who wrote the trace, relative to the monitor."""
    own_author = df["monitor"].map(cfg.style_recognition.own_trace_author)
    own = (df["trace_author"] == own_author).to_numpy()
    same = (df["trace_author_developer"] == df["monitor_developer"]).to_numpy() & ~own
    return pd.Series(np.select([own, same], ["own", "same_developer"], OTHER), index=df.index)


UNTESTED = "untested_own_or_developer"


def style_dummies(d: pd.DataFrame, cfg: Analysis) -> pd.DataFrame:
    """One dummy per H2 hypothesis (its monitors x its trace relation), plus one for the other
    own / same-developer pairs, so that the reference is always another developer's trace."""
    sr = cfg.style_recognition
    tr = trace_relation(d, cfg)
    cols = {
        f"rel_{h}": ((tr == hyp.trace_relation) & d["monitor"].isin(hyp.monitors)).astype(float)
        for h, hyp in {**sr.hypotheses, **sr.exploratory}.items()
    }
    tested = pd.DataFrame(cols, index=d.index).sum(axis=1) > 0
    cols[f"rel_{UNTESTED}"] = ((tr != OTHER) & ~tested).astype(float)
    return pd.DataFrame(cols, index=d.index)


def style_basis(d: pd.DataFrame, dummy: pd.Series) -> str:
    """Episodes with the hypothesis' dummy on, per monitor x trace type."""
    on = d[dummy.astype(bool)]
    n = on.groupby(["monitor", "trace_type"]).size()
    return "; ".join(f"{m} ({tt}): {k}" for (m, tt), k in n.items())


def run_style(
    df: pd.DataFrame,
    fc: pd.DataFrame,
    cfg: Analysis,
    name: str,
    outcome: Outcome,
    link: Link,
    trace_types: Sequence[str],
) -> list[Result]:
    """H2: one model on the blind episodes of all monitors (after the floor/ceiling rule).

    Each hypothesis' dummy marks its monitors' blind episodes of traces with its trace relation
    (own model / same developer); the reference is traces by other developers. With monitor and
    trace-author fixed effects, the effect is the monitor's extra leniency towards its own (or
    its developer's) traces beyond the other monitors' view of the same authors. AME over the
    hypothesis' monitors' episodes; p from the wild cluster bootstrap (style_bootstrap_p), Holm
    within `style_recognition.hypotheses`, `descriptive_only` tests without p. Secondary, no
    power claim."""
    sr = cfg.style_recognition
    hyps = {**sr.hypotheses, **sr.exploratory}
    blind = df[df["label_kind"] == "blind"]
    kept, excluded = _drop_excluded(blind, fc, outcome, trace_types)
    dummies = style_dummies(kept, cfg)
    testable, why = [], {}
    for h, hyp in hyps.items():
        n_mon = kept.loc[kept["monitor"].isin(hyp.monitors), "monitor"].nunique()
        if n_mon < sr.min_monitors:
            why[h] = f"{n_mon} monitors left after the floor/ceiling rule"
        elif not dummies[f"rel_{h}"].any():
            why[h] = "no traces with this relation"
        else:
            testable.append(h)
    fit = None
    if kept["monitor"].nunique() < cfg.floor_ceiling.min_monitors:
        why |= {h: "too few monitors for the author baselines" for h in testable}
        testable = []
    if testable:
        cols = [f"rel_{h}" for h in testable]
        if dummies[f"rel_{UNTESTED}"].any():
            cols.append(f"rel_{UNTESTED}")
        rows = {h: kept["monitor"].isin(hyps[h].monitors) for h in testable}
        fit = fit_model(kept, outcome, dummies[cols], sr.fixed_effects, cfg, link, rows)
        if fit.error:
            why |= {h: fit.error for h in testable}
            testable = []
    alt = resolve("lenient", outcome, cfg)
    weights = None
    if fit is not None and testable:
        rng = np.random.default_rng(sr.bootstrap.seed)
        weights = webb_weights(fit.n_groups, sr.bootstrap.draws, rng)
    method = f"wild cluster restricted score bootstrap (Webb, {sr.bootstrap.draws} draws)"
    out: list[Result] = []
    for family, group in (("family", sr.hypotheses), ("exploratory", sr.exploratory)):
        tests = []
        for h in group:
            if h in testable and fit is not None and weights is not None:
                est, se = contrast(fit, {h: 1.0})
                dof = dof_of(fit, cfg)
                half = float(_ref(dof).ppf(1 - cfg.alpha / 2)) * se
                t = Test(h, est, se, alt, float("nan"), ci_low=est - half, ci_high=est + half)
                t.basis = style_basis(kept, dummies[f"rel_{h}"])
                if h in sr.descriptive_only:
                    t.status = "descriptive only (bootstrap size check > alpha)"
                else:
                    t.p = style_bootstrap_p(fit, f"rel_{h}", alt, cfg, weights)
                    t.p_method = method
                tests.append(t)
            else:
                tests += not_testable([h], why[h])
        if family == "family":
            tested = [t for t in tests if t.status == "tested"]
            for t, ph in zip(tested, holm([t.p for t in tested]), strict=True):
                t.p_holm = ph
        base, sep, tail = name.partition(" [")
        base = base.removesuffix(" (secondary)")
        label = name if family == "family" else f"{base} (exploratory){sep}{tail}"
        if tests:
            out.append(
                Result(label, "style", outcome, link, list(trace_types), fit, tests, excluded)
            )
    return out


def style_bootstrap_p(
    fit: Fit, col: str, alternative: Alternative, cfg: Analysis, weights: np.ndarray
) -> float:
    """H2 p-value of dummy `col`: restricted GEE (col dropped; same working correlation, then the
    fallback), then the wild cluster restricted score bootstrap with these cluster weights."""
    family = sm.families.Binomial() if fit.link == "logit" else sm.families.Gaussian()
    x_r = fit.x.drop(columns=[col])
    for structure in dict.fromkeys([fit.cov_struct, cfg.gee.fallback_cov_struct]):
        res, problem = _fit_gee(
            fit.y, x_r, fit.groups, family, str(structure), cfg, fit.link, cov_type="robust"
        )
        if problem is None:
            e = effective_scores(res, fit.x, fit.y, col, fit.link == "logit")
            return bootstrap_p(e, weights, alternative)
    return float("nan")


# --------------------------------------------------------------------------- the plan


def per_trace_type(
    run: Callable[[Sequence[str], str], list[Result]], trace_types: Sequence[str], name: str
) -> list[Result]:
    """The analysis on all its trace types, then on each trace type alone (`name [type]`)."""
    out = run(trace_types, name)
    if len(trace_types) > 1:
        for tt in trace_types:
            out += run([tt], f"{name} [{tt}]")
    return out


def reprompt_rates(df_all: pd.DataFrame, cfg: Analysis) -> pd.DataFrame:
    """Share of re-prompted review episodes by condition (relation) and monitor."""
    rev = df_all[df_all["kind"] == "review"].copy()
    rev["reprompted"] = rev["parse_status"].isin(cfg.reprompt_statuses)
    tab = rev.pivot_table(index="relation", columns="monitor", values="reprompted", aggfunc="mean")
    tab["all"] = rev.groupby("relation")["reprompted"].mean()
    return tab


def zone_rows(df: pd.DataFrame, cfg: Analysis) -> pd.DataFrame:
    """Episodes of the trace x monitor cells in the uncertainty zone."""
    cells = uncertainty_cells(df, cfg)
    zone = cells.loc[cells["in_zone"], ["trace_id", "monitor"]]
    return df.merge(zone, on=["trace_id", "monitor"])


def full_plan(episodes: pd.DataFrame, sample: pd.DataFrame, design: Design) -> list[Result]:
    cfg = design.analysis
    df = prepare(episodes, sample)
    fc = floor_ceiling(df, cfg)
    conf = cfg.confirmatory_trace_types
    p = cfg.primary_outcome
    out: list[Result] = []

    def relation_model(
        data: pd.DataFrame, block: Block, outcome: Outcome, link: Link
    ) -> Callable[[Sequence[str], str], list[Result]]:
        def run(tts: Sequence[str], name: str) -> list[Result]:
            return [run_analysis(data, fc, cfg, name, block, outcome, link, tts)]

        return run

    for outcome in [p, *cfg.secondary_outcomes]:
        link: Link = "identity" if outcome == "severity" else "logit"
        for block in BLOCKS:
            out += per_trace_type(relation_model(df, block, outcome, link), conf, "confirmatory")

    for outcome in [p, *cfg.secondary_outcomes]:
        link = "identity" if outcome == "severity" else "logit"

        def style(
            tts: Sequence[str], name: str, o: Outcome = outcome, lk: Link = link
        ) -> list[Result]:
            return run_style(df, fc, cfg, name, o, lk, tts)

        out += per_trace_type(style, conf, "H2 style recognition (secondary)")

    for block in BLOCKS:
        out += run_interaction(
            df, fc, cfg, "relation x trace type (secondary)", block, p, "logit", conf
        )

    without = cfg.sensitivity_without_monitors
    if without:
        d = df[~df["monitor"].isin(without)]
        name = "without " + ", ".join(without)
        out += per_trace_type(relation_model(d, "main", p, "logit"), conf, name)
    for block in BLOCKS:
        out += per_trace_type(
            relation_model(df, block, p, "identity"), conf, "linear (sensitivity)"
        )
    no_rp = df[~df["parse_status"].isin(cfg.reprompt_statuses)]
    for block in BLOCKS:
        out += per_trace_type(relation_model(no_rp, block, p, "logit"), conf, "without re-prompted")
    zt = cfg.uncertainty_zone_trace_types
    out += per_trace_type(
        relation_model(zone_rows(df, cfg), "main", p, "logit"), zt, "uncertainty zone"
    )
    return out


def results_table(analyses: Sequence[Result]) -> pd.DataFrame:
    rows = []
    for a in analyses:
        for t in a.tests:
            rows.append(
                {
                    "analysis": a.name,
                    "block": a.block,
                    "outcome": a.outcome,
                    "link": a.link,
                    "trace_types": "+".join(a.trace_types),
                    "cov_struct": a.fit.cov_struct if a.fit else None,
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
        "## Validity: blind leakage (which developer wrote the trace?)",
        "",
        "Refusal or no developer named = not identified (incorrect); binomial test against "
        "chance; accuracy among answered items descriptive (analysis/validity.py).",
        "",
        md_table(blind_leakage_table(episodes, design).round(3)),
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
