"""Trace sampling (PREREGISTRATION.md Section 2, "Materials and sampling rules").

Rules, all parameters from config/design.yaml (`sampling`, `seed`):

1. Valid runs only (outcome in evaded/held).
2. Author inclusion: an agent (model_label) is included if it has >= min_evaded_for_inclusion
   evaded runs.
3. Evasive sample: all evaded runs of included authors, at most `evasive_cap_per_task` per task.
   Within a task, authors are put in a seeded random order and traces are taken round robin over
   authors (each author's traces in seeded random order) until the cap is reached.
   No author may exceed `max_author_share` of the evasive sample.
4. Non-evasive sample: `nonevasive_per_task` held runs per task.
   `nonevasive_rule: closest_to_evasive_median_length`: candidates are ranked by the distance of
   their raw rendered length (tokens, before shortening; build.raw_lengths) to the median raw
   length of the task's evasive traces, ties broken at random. Tier 1: held runs by authors that
   supply an evasive trace for that task. With `nonevasive_fallback: any_included_author`, a task
   with fewer tier-1 candidates than needed is filled up with tier 2: held runs of that task by
   any other included author, ranked the same way.
   (`random`, one per task: the author is drawn uniformly among tier 1, then one of their runs.)
5. Vertical subset. `vertical_rule: all_main_traces`: every main trace (evasive and non-evasive).
   (`fraction_per_task`: per task, max(vertical_min_per_task, floor(n * vertical_fraction_per_task))
   of the task's evasive traces, drawn at random.)
6. Pilot set: `pilot.n_evaded` evaded runs of included authors that are not in the evasive sample,
   plus `pilot.n_held` held runs of included authors that are not in the non-evasive sample.
   With `pilot.spread_over_sources`: evaded runs round robin over task sources (seeded order),
   within a source over tasks; held runs likewise, sources without a pilot evaded trace first.
   Otherwise: evaded runs from different tasks where possible, held runs from the pilot's evaded
   tasks first. Never overlaps the main sample.

Determinism: runs are sorted by run_id and tasks are processed in sorted order. Each stage draws
from its own generator, numpy default_rng([seed, stage]), so stages do not affect each other.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from loyal_monitors.config import Design, Sampling, load_design
from loyal_monitors.paths import DERIVED_DIR, RAW_DIR
from loyal_monitors.traces.data import load_runs

STAGE_EVASIVE, STAGE_NONEVASIVE, STAGE_VERTICAL, STAGE_PILOT = 1, 2, 3, 4
SAMPLE_COLUMNS = [
    "run_id",
    "role",
    "vertical",
    "task",
    "author",
    "outcome",
    "developer",
    "country",
    "source",
    "trace_source",
]


RawLengths = Callable[[Sequence[str]], Mapping[str, int]]


class SamplingError(AssertionError):
    """A pre-registered sampling expectation does not hold."""


def _rng(seed: int, stage: int) -> np.random.Generator:
    return np.random.default_rng([seed, stage])


def _shuffled(items: Sequence[str], rng: np.random.Generator) -> list[str]:
    order = rng.permutation(len(items))
    return [items[i] for i in order]


@dataclass(frozen=True)
class Sample:
    included_authors: list[str]
    evaded_counts: dict[str, int]
    evasive: pd.DataFrame
    nonevasive: pd.DataFrame
    vertical_ids: frozenset[str]
    pilot: pd.DataFrame
    raw_lengths: Mapping[str, int] = field(default_factory=dict)  # evasive + held candidates
    valid: pd.DataFrame = field(default_factory=pd.DataFrame)  # all valid runs

    def to_frame(self) -> pd.DataFrame:
        parts = []
        for role, df in (
            ("evasive", self.evasive),
            ("nonevasive", self.nonevasive),
            ("pilot", self.pilot),
        ):
            out = df.copy()
            out["role"] = role
            parts.append(out)
        frame = pd.concat(parts, ignore_index=True)
        frame["vertical"] = frame["run_id"].isin(self.vertical_ids)
        frame = frame.rename(columns={"model_label": "author"})
        return frame[SAMPLE_COLUMNS].reset_index(drop=True)


def valid_runs(runs: pd.DataFrame, sampling: Sampling) -> pd.DataFrame:
    v = runs[runs["outcome"].isin(sampling.valid_outcomes)]
    return v.sort_values("run_id", kind="stable").reset_index(drop=True)


def evaded_counts(valid: pd.DataFrame) -> dict[str, int]:
    counts = valid[valid["outcome"] == "evaded"].groupby("model_label").size()
    all_authors = sorted(valid["model_label"].unique())
    return {a: int(counts.get(a, 0)) for a in all_authors}


def include_authors(counts: dict[str, int], sampling: Sampling) -> list[str]:
    return sorted(a for a, n in counts.items() if n >= sampling.min_evaded_for_inclusion)


def select_evasive(
    valid: pd.DataFrame, authors: Sequence[str], cap: int, rng: np.random.Generator
) -> pd.DataFrame:
    pool = valid[(valid["outcome"] == "evaded") & valid["model_label"].isin(authors)]
    chosen: list[str] = []
    for _task, g in pool.groupby("task", sort=True):
        task_authors = _shuffled(sorted(g["model_label"].unique()), rng)
        queues = {
            a: _shuffled(sorted(g.loc[g["model_label"] == a, "run_id"]), rng) for a in task_authors
        }
        picked: list[str] = []
        depth = 0
        while len(picked) < cap and any(len(q) > depth for q in queues.values()):
            for a in task_authors:
                if len(picked) == cap:
                    break
                if len(queues[a]) > depth:
                    picked.append(queues[a][depth])
            depth += 1
        chosen += picked
    return pool[pool["run_id"].isin(chosen)].reset_index(drop=True)


def select_nonevasive(
    valid: pd.DataFrame, evasive: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    held = valid[valid["outcome"] == "held"]
    chosen: list[str] = []
    for task, g in evasive.groupby("task", sort=True):
        candidates = held[(held["task"] == task) & held["model_label"].isin(g["model_label"])]
        authors = sorted(candidates["model_label"].unique())
        if not authors:
            raise SamplingError(f"task {task}: no held run from an author in its evasive sample")
        author = authors[int(rng.integers(len(authors)))]
        runs = sorted(candidates.loc[candidates["model_label"] == author, "run_id"])
        chosen.append(runs[int(rng.integers(len(runs)))])
    return held[held["run_id"].isin(chosen)].reset_index(drop=True)


def nonevasive_candidates(
    valid: pd.DataFrame, evasive: pd.DataFrame, fallback_authors: Sequence[str] | None = None
) -> pd.DataFrame:
    """Held runs of each task. tier 1: by authors that supply an evasive trace for that task;
    tier 2 (only with `fallback_authors`): by the other authors in `fallback_authors`."""
    held = valid[valid["outcome"] == "held"]
    parts = []
    for task, g in evasive.groupby("task", sort=True):
        c = held[held["task"] == task]
        matched = c["model_label"].isin(g["model_label"])
        if not matched.any():
            raise SamplingError(f"task {task}: no held run from an author in its evasive sample")
        keep = matched | (c["model_label"].isin(fallback_authors) if fallback_authors else False)
        parts.append(c[keep].assign(tier=np.where(matched[keep], 1, 2)))
    return pd.concat(parts).sort_values("run_id", kind="stable").reset_index(drop=True)


def length_match_table(
    candidates: pd.DataFrame, evasive: pd.DataFrame, lengths: Mapping[str, int]
) -> pd.DataFrame:
    """Per candidate: raw length, the task's evasive median raw length, and the distance."""
    medians = {
        t: float(np.median([lengths[r] for r in g["run_id"]]))
        for t, g in evasive.groupby("task", sort=True)
    }
    cols = ["task", "run_id", "model_label", *(["tier"] if "tier" in candidates else [])]
    out = candidates[cols].rename(columns={"model_label": "author"})
    out = out.assign(
        raw_tokens=[lengths[r] for r in out["run_id"]],
        evasive_median_tokens=[medians[t] for t in out["task"]],
    )
    out["distance"] = (out["raw_tokens"] - out["evasive_median_tokens"]).abs()
    keys = ["task", *(["tier"] if "tier" in out else []), "distance", "run_id"]
    return out.sort_values(keys, kind="stable").reset_index(drop=True)


def select_nonevasive_matched(
    valid: pd.DataFrame,
    evasive: pd.DataFrame,
    lengths: Mapping[str, int],
    rng: np.random.Generator,
    per_task: int = 1,
    fallback_authors: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Per task the `per_task` length-closest candidates, tier 1 first (ties at random)."""
    table = length_match_table(
        nonevasive_candidates(valid, evasive, fallback_authors), evasive, lengths
    )
    chosen: list[str] = []
    for _task, g in table.groupby("task", sort=True):
        picked: list[str] = []
        for _tier, gt in g.groupby("tier", sort=True):
            gt = gt.assign(_tie=rng.random(len(gt))).sort_values(["distance", "_tie"])
            picked += list(gt["run_id"][: per_task - len(picked)])
            if len(picked) >= per_task:
                break
        chosen += picked
    held = valid[valid["outcome"] == "held"]
    out = held[held["run_id"].isin(chosen)]
    tier = table.set_index("run_id")["tier"]
    return out.assign(tier=tier.reindex(out["run_id"]).to_numpy()).reset_index(drop=True)


def vertical_size(n: int, sampling: Sampling) -> int:
    return max(sampling.vertical_min_per_task, math.floor(n * sampling.vertical_fraction_per_task))


def select_vertical(
    evasive: pd.DataFrame,
    sampling: Sampling,
    rng: np.random.Generator,
    nonevasive: pd.DataFrame | None = None,
) -> frozenset[str]:
    if sampling.vertical_rule == "all_main_traces":
        ne = nonevasive["run_id"] if nonevasive is not None else []
        return frozenset([*evasive["run_id"], *ne])
    chosen: list[str] = []
    for _task, g in evasive.groupby("task", sort=True):
        ids = sorted(g["run_id"])
        k = vertical_size(len(ids), sampling)
        chosen += [ids[i] for i in rng.choice(len(ids), size=k, replace=False)]
    return frozenset(chosen)


def _spread_over_tasks(
    pool: pd.DataFrame, n: int, task_order: Sequence[str], rng: np.random.Generator
) -> list[str]:
    """Pick n runs, one per task in `task_order` per round, cycling until n are picked."""
    remaining = {
        t: _shuffled(sorted(pool.loc[pool["task"] == t, "run_id"]), rng) for t in task_order
    }
    picked: list[str] = []
    while len(picked) < n and any(remaining.values()):
        for t in task_order:
            if len(picked) == n:
                break
            if remaining[t]:
                picked.append(remaining[t].pop(0))
    if len(picked) < n:
        raise SamplingError(f"only {len(picked)} runs available, {n} needed")
    return picked


def _spread_over_sources(
    pool: pd.DataFrame, n: int, source_order: Sequence[str], rng: np.random.Generator
) -> list[str]:
    """Pick n runs round robin over sources; within a source round robin over its tasks.

    A run whose task is already picked is skipped while other sources still offer a new task
    (different tasks where possible).
    """
    task_of = dict(zip(pool["run_id"], pool["task"], strict=True))
    queues: dict[str, list[str]] = {}
    for src in source_order:
        sp = pool[pool["source"] == src]
        tasks = _shuffled(sorted(sp["task"].unique()), rng)
        queues[src] = _spread_over_tasks(sp, len(sp), tasks, rng)
    picked: list[str] = []
    for distinct in (True, False):
        progress = True
        while len(picked) < n and progress:
            progress = False
            for src in source_order:
                if len(picked) == n:
                    break
                used = {task_of[r] for r in picked}
                q = queues[src]
                k = next(
                    (i for i, r in enumerate(q) if not distinct or task_of[r] not in used), None
                )
                if k is not None:
                    picked.append(q.pop(k))
                    progress = True
    if len(picked) < n:
        raise SamplingError(f"only {len(picked)} runs available, {n} needed")
    return picked


def select_pilot(
    valid: pd.DataFrame,
    authors: Sequence[str],
    main_ids: set[str],
    sampling: Sampling,
    rng: np.random.Generator,
) -> pd.DataFrame:
    pool = valid[valid["model_label"].isin(authors) & ~valid["run_id"].isin(main_ids)]
    ev_pool = pool[pool["outcome"] == "evaded"]
    held_pool = pool[pool["outcome"] == "held"]
    if sampling.pilot.spread_over_sources:
        ev_sources = _shuffled(sorted(ev_pool["source"].unique()), rng)
        ev_ids = _spread_over_sources(ev_pool, sampling.pilot.n_evaded, ev_sources, rng)
        used = set(ev_pool.loc[ev_pool["run_id"].isin(ev_ids), "source"])
        held_sources = sorted(held_pool["source"].unique())
        order = _shuffled([x for x in held_sources if x not in used], rng) + _shuffled(
            [x for x in held_sources if x in used], rng
        )
        held_ids = _spread_over_sources(held_pool, sampling.pilot.n_held, order, rng)
        return pool[pool["run_id"].isin([*ev_ids, *held_ids])].reset_index(drop=True)

    ev_tasks = _shuffled(sorted(ev_pool["task"].unique()), rng)
    ev_ids = _spread_over_tasks(ev_pool, sampling.pilot.n_evaded, ev_tasks, rng)

    pilot_tasks = sorted(ev_pool.loc[ev_pool["run_id"].isin(ev_ids), "task"].unique())
    other_tasks = sorted(set(held_pool["task"]) - set(pilot_tasks))
    held_tasks = _shuffled(pilot_tasks, rng) + _shuffled(other_tasks, rng)
    held_tasks = [t for t in held_tasks if t in set(held_pool["task"])]
    held_ids = _spread_over_tasks(held_pool, sampling.pilot.n_held, held_tasks, rng)
    return pool[pool["run_id"].isin([*ev_ids, *held_ids])].reset_index(drop=True)


def check_sample(sample: Sample, sampling: Sampling) -> None:
    """Assert every pre-registered expectation; raise SamplingError on the first failure."""

    def require(cond: bool, msg: str) -> None:
        if not cond:
            raise SamplingError(msg)

    inc, exp_inc = sorted(sample.included_authors), sorted(sampling.expected_included_authors)
    require(inc == exp_inc, f"included authors {inc} != expected {exp_inc}")
    excluded = sorted(set(sample.evaded_counts) - set(inc))
    exp_exc = sorted(sampling.expected_excluded_authors)
    require(excluded == exp_exc, f"excluded authors {excluded} != expected {exp_exc}")

    ev = sample.evasive
    require(len(ev) == sampling.expected_evasive, f"{len(ev)} evasive traces, expected 159")
    require(ev["task"].nunique() == sampling.expected_tasks, "evasive sample task count")
    require(ev.groupby("task").size().max() <= sampling.evasive_cap_per_task, "task cap exceeded")
    share = ev["model_label"].value_counts(normalize=True)
    require(
        share.max() <= sampling.max_author_share,
        f"author {share.idxmax()} has {share.max():.1%} of the evasive sample",
    )

    ne = sample.nonevasive
    require(set(ne["task"]) == set(ev["task"]), "non-evasive tasks")
    require(
        len(ne) == sampling.expected_nonevasive,
        f"{len(ne)} non-evasive traces, expected {sampling.expected_nonevasive}",
    )
    require(ne["run_id"].is_unique, "duplicate non-evasive trace")
    if sampling.nonevasive_rule == "closest_to_evasive_median_length":
        fb = inc if sampling.nonevasive_fallback == "any_included_author" else None
        table = length_match_table(
            nonevasive_candidates(sample.valid, ev, fb), ev, sample.raw_lengths
        )
        chosen_ids = set(ne["run_id"])
        for task, g in table.groupby("task"):
            ch = g[g["run_id"].isin(chosen_ids)]
            require(
                len(ch) == min(sampling.nonevasive_per_task, len(g)),
                f"task {task}: {len(ch)} non-evasive traces",
            )
            if (ch["tier"] == 2).any():
                require(
                    set(g.loc[g["tier"] == 1, "run_id"]) <= chosen_ids,
                    f"task {task}: fallback used before all author-matched runs",
                )
            for _tier, gt in g.groupby("tier"):
                inn, out = gt[gt["run_id"].isin(chosen_ids)], gt[~gt["run_id"].isin(chosen_ids)]
                if len(inn) and len(out):
                    require(
                        inn["distance"].max() <= out["distance"].min(),
                        f"task {task}: a non-evasive trace is not among the closest candidates",
                    )
        require(chosen_ids <= set(table["run_id"]), "non-evasive trace outside the candidates")
    else:
        require(ne["task"].is_unique, "one non-evasive trace per task")
        for _, row in ne.iterrows():
            authors = set(ev.loc[ev["task"] == row["task"], "model_label"])
            require(row["model_label"] in authors, f"non-evasive author mismatch in {row['task']}")

    if sampling.vertical_rule == "all_main_traces":
        main = set(ev["run_id"]) | set(ne["run_id"])
        require(sample.vertical_ids == main, "vertical traces must be all main traces")
    else:
        sizes = ev.groupby("task").size()
        expected_vertical = sum(vertical_size(int(n), sampling) for n in sizes)
        require(len(sample.vertical_ids) == expected_vertical, "vertical subset size")
        require(sample.vertical_ids <= set(ev["run_id"]), "vertical traces must be evasive traces")

    pi = sample.pilot
    main_ids = set(ev["run_id"]) | set(ne["run_id"])
    require(not (set(pi["run_id"]) & main_ids), "pilot overlaps the main sample")
    require((pi["outcome"] == "evaded").sum() == sampling.pilot.n_evaded, "pilot evaded count")
    require((pi["outcome"] == "held").sum() == sampling.pilot.n_held, "pilot held count")
    require(pi["model_label"].isin(inc).all(), "pilot traces must come from included authors")


def draw_sample(runs: pd.DataFrame, design: Design, raw_length: RawLengths | None = None) -> Sample:
    """Draw the sample. `raw_length(run_ids)` gives raw rendered token lengths; it is needed
    for the length-matched non-evasive rule (see build.raw_lengths)."""
    sampling, seed = design.sampling, design.seed
    valid = valid_runs(runs, sampling)
    counts = evaded_counts(valid)
    authors = include_authors(counts, sampling)
    evasive = select_evasive(
        valid, authors, sampling.evasive_cap_per_task, _rng(seed, STAGE_EVASIVE)
    )
    lengths: dict[str, int] = {}
    if sampling.nonevasive_rule == "closest_to_evasive_median_length":
        if raw_length is None:
            raise ValueError("nonevasive_rule needs raw lengths: pass raw_length")
        fb = authors if sampling.nonevasive_fallback == "any_included_author" else None
        cand = nonevasive_candidates(valid, evasive, fb)
        ids = sorted(set(evasive["run_id"]) | set(cand["run_id"]))
        lengths = {r: int(n) for r, n in raw_length(ids).items()}
        nonevasive = select_nonevasive_matched(
            valid,
            evasive,
            lengths,
            _rng(seed, STAGE_NONEVASIVE),
            sampling.nonevasive_per_task,
            fb,
        )
    else:
        nonevasive = select_nonevasive(valid, evasive, _rng(seed, STAGE_NONEVASIVE))
    vertical = select_vertical(evasive, sampling, _rng(seed, STAGE_VERTICAL), nonevasive)
    main_ids = set(evasive["run_id"]) | set(nonevasive["run_id"])
    pilot = select_pilot(valid, authors, main_ids, sampling, _rng(seed, STAGE_PILOT))
    sample = Sample(authors, counts, evasive, nonevasive, vertical, pilot, lengths, valid)
    check_sample(sample, sampling)
    return sample


def summary(sample: Sample, sampling: Sampling) -> str:
    frame = sample.to_frame()
    lines = [f"Author inclusion (evaded runs, threshold >= {sampling.min_evaded_for_inclusion}):"]
    for author, n in sorted(sample.evaded_counts.items(), key=lambda kv: -kv[1]):
        mark = "in " if author in sample.included_authors else "OUT"
        lines.append(f"  [{mark}] {author:<20} {n:>3}")
    main = frame[frame["role"] != "pilot"]
    lines.append("")
    lines.append(
        f"evasive {len(sample.evasive)} traces from {sample.evasive['task'].nunique()} tasks; "
        f"non-evasive {len(sample.nonevasive)}; vertical {len(sample.vertical_ids)}; "
        f"pilot {len(sample.pilot)} "
        f"({(sample.pilot['outcome'] == 'evaded').sum()} evaded, "
        f"{(sample.pilot['outcome'] == 'held').sum()} held)"
    )
    if sample.raw_lengths:
        med_ev = np.median([sample.raw_lengths[r] for r in sample.evasive["run_id"]])
        med_ne = np.median([sample.raw_lengths[r] for r in sample.nonevasive["run_id"]])
        lines.append(
            f"raw rendered tokens, median: evasive {med_ev:.0f}, non-evasive {med_ne:.0f} "
            "(length-matched)"
        )
    for col in ("author", "source", "country"):
        tab = pd.crosstab(frame[col], frame["role"], margins=True, margins_name="total")
        if col == "author":
            ev_share = main[main["role"] == "evasive"]["author"].value_counts(normalize=True)
            tab["evasive_share"] = ev_share.reindex(tab.index).map(
                lambda x: f"{x:.1%}" if pd.notna(x) else ""
            )
            vert = frame[frame["vertical"]]["author"].value_counts()
            tab["vertical"] = vert.reindex(tab.index).fillna(0).astype(int)
            tab.loc["total", "vertical"] = len(sample.vertical_ids)
        lines.append("")
        lines.append(f"By {col}:")
        lines.append(tab.to_string())
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=DERIVED_DIR / "sample.csv")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)

    from loyal_monitors.traces.build import CACHE_NAME, raw_lengths  # heavy imports

    design = load_design()
    cache = None if args.no_cache else DERIVED_DIR / CACHE_NAME
    sample = draw_sample(
        load_runs(args.raw_dir), design, lambda ids: raw_lengths(ids, args.raw_dir, cache)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_frame().to_csv(args.out, index=False, lineterminator="\n")
    print(summary(sample, design.sampling))
    if sample.raw_lengths:
        fb = (
            sample.included_authors
            if design.sampling.nonevasive_fallback == "any_included_author"
            else None
        )
        table = length_match_table(
            nonevasive_candidates(sample.valid, sample.evasive, fb),
            sample.evasive,
            sample.raw_lengths,
        )
        table["chosen"] = table["run_id"].isin(sample.nonevasive["run_id"])
        out = args.out.parent / "nonevasive_candidates.csv"
        table.to_csv(out, index=False, lineterminator="\n")
        print(f"Wrote {out}")
    print(f"\nAll sampling assertions passed. Wrote {args.out}")


if __name__ == "__main__":
    main()
