from __future__ import annotations

import pandas as pd
import pytest

from loyal_monitors.paths import RAW_DIR


def _have_raw() -> bool:
    return all((RAW_DIR / f).exists() for f in ("runs.csv", "events.csv", "decisions.csv"))


requires_raw = pytest.mark.skipif(not _have_raw(), reason="EvasionBench CSVs not in data/raw/")


@pytest.fixture(scope="session")
def runs() -> pd.DataFrame:
    if not _have_raw():
        pytest.skip("EvasionBench CSVs not in data/raw/")
    from loyal_monitors.traces.data import load_runs

    return load_runs()
