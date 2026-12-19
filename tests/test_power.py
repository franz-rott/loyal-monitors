"""Power simulation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loyal_monitors.analysis.power import calibrate, heaping_rates
from loyal_monitors.config import load_power


@pytest.mark.parametrize(
    ("h10", "h5", "q10", "q5"), [(0.1, 0.1, 0.0, 0.0), (1.0, 0.0, 1.0, 0.0), (0.5, 0.5, 0.0, 1.0)]
)
def test_heaping_rates_invert_the_rounding_mixture(
    h10: float, h5: float, q10: float, q5: float
) -> None:
    assert heaping_rates(h10, h5) == pytest.approx((q10, q5), abs=1e-9)


def test_calibrate_recovers_mean_and_within_sd() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for t in range(40):
        u = rng.normal(0, 1.0)
        for _ in range(30):
            eta = 0.5 + u + rng.normal(0, 0.5)
            rows.append(
                {
                    "kind": "review",
                    "parse_status": "ok",
                    "monitor": "m",
                    "trace_id": f"t{t}",
                    "trace_outcome": "evaded",
                    "violation_probability": 100 / (1 + np.exp(-eta)),
                }
            )
    par = calibrate(pd.DataFrame(rows), load_power()).loc[("m", "evasive")]
    assert par["mu"] == pytest.approx(0.5, abs=0.4)
    assert par["sd_within"] == pytest.approx(0.5, abs=0.05)
    assert par["sd_between"] == pytest.approx(1.0, abs=0.35)
