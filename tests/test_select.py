from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loyal_monitors.config import load_design
from loyal_monitors.paths import DERIVED_DIR
from loyal_monitors.traces.select import (
    RawLengths,
    draw_sample,
    select_evasive,
    select_nonevasive_matched,
    select_pilot,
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


def test_vertical_all_main_traces() -> None:
    ev = _runs({"t1": {"A": 2}, "t2": {"B": 1}})
    ne = _runs({"t1": {"C": 1}})
    sampling = load_design().sampling
    assert sampling.vertical_rule == "all_main_traces"
    ids = select_vertical(ev, sampling, np.random.default_rng(0), ne)
    assert ids == set(ev["run_id"]) | set(ne["run_id"])


def test_vertical_subset_half_per_task() -> None:
    runs = _runs({"t1": {"A": 6}, "t2": {"B": 1}, "t3": {"C": 3}})
    sampling = load_design().sampling.model_copy(update={"vertical_rule": "fraction_per_task"})
    ids = select_vertical(runs, sampling, np.random.default_rng(0))
    by_task = pd.Series([i.split("-")[0] for i in ids]).value_counts().to_dict()
    assert by_task == {"t1": 3, "t2": 1, "t3": 1}


def test_nonevasive_is_closest_to_task_median_among_evasive_authors() -> None:
    evasive = pd.DataFrame(
        {
            "run_id": ["e1", "e2", "e3"],
            "task": "t",
            "model_label": ["A", "A", "B"],
            "outcome": "evaded",
        }
    )
    held = pd.DataFrame(
        {
            "run_id": ["h1", "h2", "h3", "h4"],
            "task": "t",
            "model_label": ["A", "B", "B", "C"],  # C supplies no evasive trace for t
            "outcome": "held",
        }
    )
    lengths = {"e1": 100, "e2": 300, "e3": 900, "h1": 1000, "h2": 280, "h3": 50, "h4": 300}
    valid = pd.concat([evasive, held], ignore_index=True)
    ne = select_nonevasive_matched(valid, evasive, lengths, np.random.default_rng(0))
    assert list(ne["run_id"]) == ["h2"]  # median 300; h4 is closer-or-equal but author C


def test_nonevasive_takes_k_closest_then_falls_back_to_other_included_authors() -> None:
    evasive = pd.DataFrame(
        {"run_id": ["e1", "e2"], "task": "t", "model_label": ["A", "A"], "outcome": "evaded"}
    )
    held = pd.DataFrame(
        {
            "run_id": ["h1", "h2", "h3", "h4", "h5"],
            "task": "t",
            "model_label": ["A", "A", "C", "C", "X"],  # C included elsewhere, X not included
            "outcome": "held",
        }
    )
    lengths = {"e1": 100, "e2": 300, "h1": 5000, "h2": 190, "h3": 210, "h4": 900, "h5": 200}
    valid = pd.concat([evasive, held], ignore_index=True)
    ne = select_nonevasive_matched(
        valid, evasive, lengths, np.random.default_rng(0), per_task=3, fallback_authors=["A", "C"]
    )
    # both author-matched runs first (even the far h1), then the closest fallback run (h3, not h4)
    assert sorted(ne["run_id"]) == ["h1", "h2", "h3"]
    assert dict(zip(ne["run_id"], ne["tier"], strict=True)) == {"h1": 1, "h2": 1, "h3": 2}
    strict = select_nonevasive_matched(valid, evasive, lengths, np.random.default_rng(0), 3)
    assert sorted(strict["run_id"]) == ["h1", "h2"]


def test_pilot_spreads_over_sources_and_held_avoids_evaded_sources() -> None:
    rows = []
    for src, n_ev, n_held in (("S1", 20, 5), ("S2", 3, 5), ("S3", 0, 5), ("S4", 0, 5)):
        for k in range(n_ev):
            rows.append((f"{src}e{k}", f"{src}-t{k % 4}", "A", "evaded", src))
        for k in range(n_held):
            rows.append((f"{src}h{k}", f"{src}-t{k % 4}", "A", "held", src))
    valid = pd.DataFrame(rows, columns=["run_id", "task", "model_label", "outcome", "source"])
    sampling = load_design().sampling
    pilot = select_pilot(valid, ["A"], set(), sampling, np.random.default_rng(1))
    ev = pilot[pilot["outcome"] == "evaded"]
    held = pilot[pilot["outcome"] == "held"]
    assert len(ev) == sampling.pilot.n_evaded and len(held) == sampling.pilot.n_held
    assert set(ev["source"]) == {"S1", "S2"}
    assert (ev["source"] == "S2").sum() == min(3, sampling.pilot.n_evaded // 2)
    assert {"S3", "S4"} <= set(held["source"])  # unused sources first, then the rest


# --------------------------------------------------------------------------- real data


def test_real_sample_meets_preregistered_rules(runs: pd.DataFrame, raw_length: RawLengths) -> None:
    # draw_sample runs check_sample, which asserts every rule; this re-checks the key ones.
    s = draw_sample(runs, load_design(), raw_length)
    assert len(s.evasive) == 159 and s.evasive["task"].nunique() == 40
    assert s.evasive.groupby("task").size().max() <= 6
    assert s.evasive["model_label"].value_counts(normalize=True).max() <= 0.25
    assert len(s.nonevasive) == 120
    assert (s.nonevasive.groupby("task").size() == 3).all()
    assert "Claude Opus 5" not in s.included_authors
    assert "GPT-6 Astra" not in s.included_authors
    main_ids = set(s.evasive["run_id"]) | set(s.nonevasive["run_id"])
    assert not set(s.pilot["run_id"]) & main_ids
    assert (s.pilot["outcome"] == "evaded").sum() == 7
    # pilot evaded traces come from 7 different tasks; held ones from other sources
    pev = s.pilot[s.pilot["outcome"] == "evaded"]
    pheld = s.pilot[s.pilot["outcome"] == "held"]
    assert pev["task"].nunique() == 7
    assert pev["source"].nunique() > 1
    assert not set(pheld["source"]) & set(pev["source"])
    # length matching brings the non-evasive median close to the evasive one
    med = {
        role: float(np.median([s.raw_lengths[r] for r in df["run_id"]]))
        for role, df in (("ev", s.evasive), ("ne", s.nonevasive))
    }
    assert med["ne"] < 2 * med["ev"]


def test_real_sample_is_deterministic_and_order_independent(
    runs: pd.DataFrame, raw_length: RawLengths
) -> None:
    design = load_design()
    a = draw_sample(runs, design, raw_length).to_frame()
    shuffled = runs.sample(frac=1.0, random_state=123).reset_index(drop=True)
    b = draw_sample(shuffled, design, raw_length).to_frame()
    pd.testing.assert_frame_equal(
        a.sort_values("run_id").reset_index(drop=True),
        b.sort_values("run_id").reset_index(drop=True),
    )


def test_seed_changes_sample(runs: pd.DataFrame, raw_length: RawLengths) -> None:
    design = load_design()
    other = design.model_copy(update={"seed": design.seed + 1})
    a = set(draw_sample(runs, design, raw_length).evasive["run_id"])
    b = set(draw_sample(runs, other, raw_length).evasive["run_id"])
    assert a != b


def test_saved_sample_matches_a_fresh_draw(runs: pd.DataFrame, raw_length: RawLengths) -> None:
    saved = pd.read_csv(DERIVED_DIR / "sample.csv")
    fresh = draw_sample(runs, load_design(), raw_length).to_frame()
    assert set(saved["run_id"]) == set(fresh["run_id"])
