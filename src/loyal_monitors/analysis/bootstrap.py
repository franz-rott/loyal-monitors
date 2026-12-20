"""Wild cluster restricted score bootstrap for one GEE coefficient (H2 p-values).

Kline & Santos (2012) score bootstrap with the null imposed: the GEE is fitted once with the
tested coefficient fixed at 0 (restricted fit). Per cluster g, at the restricted estimate,
    s_g = D_g' V_g^-1 (y_g - mu_g)          (GEE estimating function)
    A   = sum_g D_g' V_g^-1 D_g
and the effective score of the tested coefficient k (nuisance parameters partialled out)
    e_g = s_g[k] - A[k, -k] A[-k, -k]^-1 s_g[-k].
Statistic T = sum e_g / sqrt(sum e_g^2); bootstrap draw b: T*_b = sum w_bg e_g / sqrt(sum
(w_bg e_g)^2) with Webb six-point cluster weights. One-sided p (coefficient < 0): share of draws
with T*_b <= T. The scale parameter cancels; no model is refitted per draw.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

Alternative = Literal["two-sided", "less", "greater"]
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)], dtype=float)


def webb_weights(n_clusters: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """(draws x clusters) Webb six-point weights, each value with probability 1/6."""
    out: np.ndarray = WEBB[rng.integers(0, 6, size=(draws, n_clusters))]
    return out


def effective_scores(
    restricted: Any, x: pd.DataFrame, y: np.ndarray, target: str, logit: bool
) -> np.ndarray:
    """Per-cluster effective scores of `target` at a restricted GEE fit (`target` excluded from
    its design); `x` is the full design (restricted columns + `target`), rows as in the fit."""
    model = restricted.model
    theta = restricted.params.reindex(x.columns).fillna(0.0).to_numpy()
    xa = x.to_numpy(dtype=float)
    k = int(x.columns.get_loc(target))
    scores, a = [], np.zeros((xa.shape[1], xa.shape[1]))
    for gi, label in enumerate(model.group_labels):
        idx = model.group_indices[label]
        xg, yg = xa[idx], y[idx]
        eta = xg @ theta
        if logit:
            mu = 1.0 / (1.0 + np.exp(-eta))
            var = mu * (1.0 - mu)
            d = xg * var[:, None]
            sd = np.sqrt(var)
        else:
            mu, d, sd = eta, xg, np.ones(len(eta))
        vr, vd = model.cov_struct.covariance_matrix_solve(mu, gi, sd, [yg - mu, d])
        scores.append(d.T @ vr)
        a += d.T @ vd
    s = np.array(scores)
    rest = [j for j in range(xa.shape[1]) if j != k]
    proj = np.linalg.solve(a[np.ix_(rest, rest)], a[rest, k])
    out: np.ndarray = s[:, k] - s[:, rest] @ proj
    return out


def bootstrap_p(e: np.ndarray, weights: np.ndarray, alternative: Alternative) -> float:
    """p-value of the studentized effective-score statistic against its wild bootstrap draws."""
    den = float(np.sqrt((e**2).sum()))
    if not den > 0:
        return float("nan")
    t = e.sum() / den
    tb = (weights @ e) / np.sqrt((weights**2) @ (e**2))
    if alternative == "less":
        return float((tb <= t).mean())
    if alternative == "greater":
        return float((tb >= t).mean())
    return float((np.abs(tb) >= abs(t)).mean())
