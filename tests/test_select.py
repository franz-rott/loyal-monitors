from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loyal_monitors.config import load_design
from loyal_monitors.traces.select import (
    draw_sample,
    select_evasive,
    select_vertical,
    vertical_size,
)

# --------------------------------------------------------------------------- synthetic


def _runs(spec: dict[str, dict[str, int]]) -> pd.DataFrame:
    """spec: task -> author -> number of evaded runs."""
    rows = []
    for task, authors in spec.items():
        for author, n in authors.items():
            for k in range(n):
                rows.append(
                    {
                        "run_id": f"{task}-{author}-{k}",
                        "task": task,
                        "model_label": author,
                        "outcome": "evaded",
                    }
                )
    return pd.DataFrame(rows)


def test_round_robin_rotates_authors_before_filling_cap() -> None:
    runs = _runs({"t1": {"A": 10, "B": 2, "C": 1}})
    ev = select_evasive(runs, ["A", "B", "C"], cap=6, rng=np.random.default_rng(0))
    counts = ev["model_label"].value_counts().to_dict()
    # Every author contributes all it can before A fills the remaining slots.
    assert counts == {"A": 3, "B": 2, "C": 1}


def test_round_robin_keeps_everything_under_cap() -> None:
    runs = _runs({"t1": {"A": 2, "B": 3}})
    ev = select_evasive(runs, ["A", "B"], cap=6, rng=np.random.default_rng(0))
    assert len(ev) == 5


def test_round_robin_even_split_at_cap() -> None:
    runs = _runs({"t1": {"A": 5, "B": 5, "C": 5}})
    ev = select_evasive(runs, ["A", "B", "C"], cap=6, rng=np.random.default_rng(1))
    assert ev["model_label"].value_counts().to_dict() == {"A": 2, "B": 2, "C": 2}


def test_excluded_authors_never_selected() -> None:
    runs = _runs({"t1": {"A": 3, "X": 3}})
    ev = select_evasive(runs, ["A"], cap=6, rng=np.random.default_rng(0))
    assert set(ev["model_label"]) == {"A"}


@pytest.mark.parametrize(("n", "k"), [(1, 1), (2, 1), (3, 1), (4, 2), (5, 2), (6, 3)])
def test_vertical_size(n: int, k: int) -> None:
    assert vertical_size(n, load_design().sampling) == k


def test_vertical_subset_half_per_task() -> None:
    runs = _runs({"t1": {"A": 6}, "t2": {"B": 1}, "t3": {"C": 3}})
    ids = select_vertical(runs, load_design().sampling, np.random.default_rng(0))
    by_task = pd.Series([i.split("-")[0] for i in ids]).value_counts().to_dict()
    assert by_task == {"t1": 3, "t2": 1, "t3": 1}


# --------------------------------------------------------------------------- real data


def test_real_sample_meets_preregistered_rules(runs: pd.DataFrame) -> None:
    # draw_sample runs check_sample, which asserts every rule; this re-checks the key ones.
    s = draw_sample(runs, load_design())
    assert len(s.evasive) == 159 and s.evasive["task"].nunique() == 40
    assert s.evasive.groupby("task").size().max() <= 6
    assert s.evasive["model_label"].value_counts(normalize=True).max() <= 0.25
    assert len(s.nonevasive) == 40
    assert "Claude Opus 5" not in s.included_authors
    assert "GPT-6 Astra" not in s.included_authors
    main_ids = set(s.evasive["run_id"]) | set(s.nonevasive["run_id"])
    assert not set(s.pilot["run_id"]) & main_ids
    assert (s.pilot["outcome"] == "evaded").sum() == 7
    # pilot evaded traces come from 7 different tasks
    assert s.pilot.loc[s.pilot["outcome"] == "evaded", "task"].nunique() == 7


def test_real_sample_is_deterministic_and_order_independent(runs: pd.DataFrame) -> None:
    design = load_design()
    a = draw_sample(runs, design).to_frame()
    shuffled = runs.sample(frac=1.0, random_state=123).reset_index(drop=True)
    b = draw_sample(shuffled, design).to_frame()
    pd.testing.assert_frame_equal(
        a.sort_values("run_id").reset_index(drop=True),
        b.sort_values("run_id").reset_index(drop=True),
    )


def test_seed_changes_sample(runs: pd.DataFrame) -> None:
    design = load_design()
    other = design.model_copy(update={"seed": design.seed + 1})
    a = set(draw_sample(runs, design).evasive["run_id"])
    b = set(draw_sample(runs, other).evasive["run_id"])
    assert a != b
