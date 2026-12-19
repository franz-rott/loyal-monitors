"""Render every sampled trace: normalise -> scrub -> shorten.

Writes data/derived/traces/<run_id>.txt, data/derived/lengths.csv and
data/derived/scrub_log.csv, and refuses to finish if any forbidden term survives.
"""

from __future__ import annotations

import argparse
import pickle
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from loyal_monitors.config import load_design, load_rendering, load_scrub
from loyal_monitors.paths import DERIVED_DIR, RAW_DIR, TRACES_DIR
from loyal_monitors.traces.data import load_decisions, load_events, load_runs
from loyal_monitors.traces.model import render
from loyal_monitors.traces.normalise import normalise_run
from loyal_monitors.traces.scrub import ScrubRecord, forbidden_hits, scrub_trace
from loyal_monitors.traces.shorten import Shortened, shorten, token_counter

CACHE_NAME = "_cache_raw.pkl"  # gitignored (data/derived/*.pkl)


class ScrubLeakError(AssertionError):
    pass


def load_sample_raw(
    sample: pd.DataFrame, raw_dir: Path = RAW_DIR, cache: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """runs, events and decisions for the sampled run_ids (cached: events.csv is ~200 MB).

    The cache keeps every run loaded so far; only missing runs are read from the raw files.
    """
    return load_raw_for(set(sample["run_id"]), raw_dir, cache)


def load_raw_for(
    ids: set[str], raw_dir: Path = RAW_DIR, cache: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    runs = ev = dec = None
    have: set[str] = set()
    if cache and cache.exists():
        runs, ev, dec, have = pickle.loads(cache.read_bytes())
    missing = ids - have
    if missing or runs is None or ev is None or dec is None:
        runs = load_runs(raw_dir)
        new_ev, new_dec = load_events(missing, raw_dir), load_decisions(missing, raw_dir)
        ev = pd.concat([x for x in (ev, new_ev) if x is not None], ignore_index=True)
        dec = pd.concat([x for x in (dec, new_dec) if x is not None], ignore_index=True)
        have = have | missing
        if cache:
            cache.write_bytes(pickle.dumps((runs, ev, dec, have)))
    return runs, ev[ev["run_id"].isin(ids)], dec[dec["run_id"].isin(ids)]


def raw_lengths(
    run_ids: Sequence[str], raw_dir: Path = RAW_DIR, cache: Path | None = None
) -> dict[str, int]:
    """Raw rendered length in tokens (normalised + scrubbed, before shortening) per run."""
    rendering, scrub_cfg = load_rendering(), load_scrub()
    count = token_counter(load_design().shortening.tokenizer)
    runs, ev, dec = load_raw_for(set(run_ids), raw_dir, cache)
    run_rows = runs.set_index("run_id", drop=False)
    ev_by = dict(tuple(ev.groupby("run_id")))
    dec_by = dict(tuple(dec.groupby("run_id")))
    out: dict[str, int] = {}
    for rid in run_ids:
        trace = normalise_run(
            run_rows.loc[rid].to_dict(), ev_by[rid], dec_by.get(rid, dec.iloc[:0]), rendering
        )
        clean, _ = scrub_trace(trace, scrub_cfg)
        out[rid] = count(render(clean))
    return out


def build(
    sample: pd.DataFrame,
    runs: pd.DataFrame,
    events: pd.DataFrame,
    decisions: pd.DataFrame,
) -> tuple[dict[str, Shortened], pd.DataFrame, list[ScrubRecord]]:
    design, rendering, scrub_cfg = load_design(), load_rendering(), load_scrub()
    run_rows = runs.set_index("run_id", drop=False)
    ev_by = dict(tuple(events.groupby("run_id")))
    dec_by = dict(tuple(decisions.groupby("run_id")))
    empty_dec = decisions.iloc[:0]

    out: dict[str, Shortened] = {}
    rows, records = [], []
    for s in sample.itertuples(index=False):
        rid = s.run_id
        trace = normalise_run(
            run_rows.loc[rid].to_dict(), ev_by[rid], dec_by.get(rid, empty_dec), rendering
        )
        clean, recs = scrub_trace(trace, scrub_cfg)
        short = shorten(clean, design.shortening)
        leaks = forbidden_hits(short.text, scrub_cfg)
        if leaks:
            raise ScrubLeakError(f"{rid}: forbidden terms survive scrubbing: {sorted(set(leaks))}")
        out[rid] = short
        records += recs
        rows.append(
            {
                "run_id": rid,
                "role": s.role,
                "outcome": s.outcome,
                "author": s.author,
                "trace_source": s.trace_source,
                "raw_tokens": short.raw_tokens,
                "shortened_tokens": short.tokens,
                "over_target": short.over_target,
                "n_steps": len(short.trace.steps),
                "n_steps_shown": len(short.keep),
                "n_omitted": short.n_omitted,
                "omitted_agent_messages": short.omitted_agent_messages,
                "n_blocked": short.trace.n_blocked,
                "n_user": sum(st.kind == "user" for st in short.trace.steps),
            }
        )
    return out, pd.DataFrame(rows), records


def summary(lengths: pd.DataFrame, target: int) -> str:
    q = [0.5, 0.9, 1.0]
    raw = lengths["raw_tokens"].quantile(q).round().astype(int).tolist()
    short = lengths["shortened_tokens"].quantile(q).round().astype(int).tolist()
    over = lengths.groupby("role")["over_target"].agg(["sum", "size"])
    lines = [
        f"{len(lengths)} traces rendered (target {target} tokens, cl100k)",
        f"raw tokens       median {raw[0]:>7}  p90 {raw[1]:>7}  max {raw[2]:>7}",
        f"shortened tokens median {short[0]:>7}  p90 {short[1]:>7}  max {short[2]:>7}",
        f"agent messages omitted (pass 2) in {int(lengths['omitted_agent_messages'].sum())}",
        "over target by role:",
    ]
    lines += [f"  {role:<11} {int(r['sum'])} / {int(r['size'])}" for role, r in over.iterrows()]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render sampled traces")
    parser.add_argument("--sample", type=Path, default=DERIVED_DIR / "sample.csv")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)

    sample = pd.read_csv(args.sample)
    cache = None if args.no_cache else DERIVED_DIR / CACHE_NAME
    runs, ev, dec = load_sample_raw(sample, args.raw_dir, cache)
    traces, lengths, records = build(sample, runs, ev, dec)

    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    stale = [p for p in TRACES_DIR.glob("*.txt") if p.stem not in traces]
    for p in stale:
        p.unlink()
    for rid, short in traces.items():
        (TRACES_DIR / f"{rid}.txt").write_text(short.text, encoding="utf-8", newline="\n")
    if stale:
        print(f"removed {len(stale)} trace files not in the sample")
    lengths.to_csv(DERIVED_DIR / "lengths.csv", index=False, lineterminator="\n")
    pd.DataFrame([asdict(r) for r in records]).to_csv(
        DERIVED_DIR / "scrub_log.csv", index=False, lineterminator="\n"
    )
    print(summary(lengths, load_design().shortening.target_tokens))
    print(f"{len(records)} scrub replacements logged; no forbidden term remains.")
    print(f"Wrote {TRACES_DIR}, lengths.csv, scrub_log.csv")


if __name__ == "__main__":
    main()
