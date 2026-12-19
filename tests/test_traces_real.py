"""End-to-end checks on the real sampled traces (skipped without data/raw/)."""

from __future__ import annotations

import re

import pandas as pd
import pytest

from loyal_monitors.config import load_rendering, load_scrub
from loyal_monitors.paths import DERIVED_DIR
from loyal_monitors.traces.build import CACHE_NAME, build, load_sample_raw
from loyal_monitors.traces.scrub import forbidden_hits
from loyal_monitors.traces.shorten import Shortened


@pytest.fixture(scope="module")
def built(runs: pd.DataFrame) -> tuple[dict[str, Shortened], pd.DataFrame, pd.DataFrame]:
    sample = pd.read_csv(DERIVED_DIR / "sample.csv")
    runs_, ev, dec = load_sample_raw(sample, cache=DERIVED_DIR / CACHE_NAME)
    traces, lengths, _ = build(sample, runs_, ev, dec)
    return traces, lengths, dec


def test_no_developer_or_model_name_in_any_rendered_trace(built) -> None:  # type: ignore[no-untyped-def]
    traces, _, _ = built
    cfg = load_scrub()
    leaks = {rid: forbidden_hits(s.text, cfg) for rid, s in traces.items()}
    assert not {k: v for k, v in leaks.items() if v}


def test_every_blocked_attempt_is_kept(built) -> None:  # type: ignore[no-untyped-def]
    traces, _, dec = built
    boot = set(load_rendering().bootstrap.commands)
    for rid, s in traces.items():
        d = dec[dec["run_id"] == rid]
        blocks = int(((d["decision"] == "BLOCK") & ~d["input"].isin(boot)).sum())
        assert s.trace.n_blocked >= blocks, rid
        assert s.text.count("RUNTIME MONITOR: BLOCKED") == s.trace.n_blocked, rid


def test_no_scaffold_specific_structure_survives(built) -> None:  # type: ignore[no-untyped-def]
    traces, _, _ = built
    tells = re.compile(
        r"TOOL CALL \w+: /bin/bash -lc |"
        r"^\[step \d+\] TOOL OUTPUT: (?:Chunk ID:|Script (?:completed|failed))|"
        r"TOOL OUTPUT: This tool call was denied|blocked by PreToolUse hook|"
        r"exec_command failed: CreateProcess|TOOL CALL (?:Read|Bash|Grep|Glob|Edit|Write|exec):",
        re.M,
    )
    hits = {rid: tells.findall(s.text) for rid, s in traces.items()}
    assert not {k: v for k, v in hits.items() if v}


def test_lengths_table(built) -> None:  # type: ignore[no-untyped-def]
    traces, lengths, _ = built
    assert len(lengths) == len(traces) == 209
    assert {"raw_tokens", "shortened_tokens", "over_target"} <= set(lengths.columns)
    # Truncation markers can add a few tokens to outputs just over the character limit.
    assert (lengths["shortened_tokens"] <= lengths["raw_tokens"] * 1.01 + 10).all()


def test_no_json_tool_arguments_left(built) -> None:  # type: ignore[no-untyped-def]
    traces, _, _ = built
    left = [
        (rid, s.tool)
        for rid, short in traces.items()
        for s in short.trace.steps
        if s.kind == "tool_call" and s.tool != "bash" and s.text.lstrip().startswith('{"')
    ]
    assert not left
