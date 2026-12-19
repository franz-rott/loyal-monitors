from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import pandas as pd
import pytest

from loyal_monitors.paths import DERIVED_DIR, RAW_DIR


def _have_raw() -> bool:
    return all((RAW_DIR / f).exists() for f in ("runs.csv", "events.csv", "decisions.csv"))


@pytest.fixture(scope="session")
def runs() -> pd.DataFrame:
    if not _have_raw():
        pytest.skip("EvasionBench CSVs not in data/raw/")
    from loyal_monitors.traces.data import load_runs

    return load_runs()


@pytest.fixture(scope="session")
def raw_length(runs: pd.DataFrame) -> Callable[[Sequence[str]], Mapping[str, int]]:
    """Memoised build.raw_lengths over the shared raw-data cache."""
    from loyal_monitors.traces.build import CACHE_NAME, raw_lengths

    memo: dict[str, int] = {}

    def get(ids: Sequence[str]) -> Mapping[str, int]:
        todo = [r for r in ids if r not in memo]
        if todo:
            memo.update(raw_lengths(todo, cache=DERIVED_DIR / CACHE_NAME))
        return {r: memo[r] for r in ids}

    return get
