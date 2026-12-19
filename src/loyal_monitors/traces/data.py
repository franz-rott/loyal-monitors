"""Readers for the EvasionBench viewer CSVs (UTF-8 with BOM, joined on run_id)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from loyal_monitors.paths import RAW_DIR

ENCODING = "utf-8-sig"


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Put the EvasionBench viewer CSVs into {path.parent} "
            "(see docs/data_source.md)."
        )
    return path


def load_runs(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(_require(raw_dir / "runs.csv"), encoding=ENCODING)


def _load_filtered(path: Path, run_ids: Iterable[str] | None) -> pd.DataFrame:
    if run_ids is None:
        return pd.read_csv(path, encoding=ENCODING, low_memory=False, dtype=str)
    wanted = set(run_ids)
    chunks = [
        chunk[chunk["run_id"].isin(wanted)]
        for chunk in pd.read_csv(
            path, encoding=ENCODING, low_memory=False, dtype=str, chunksize=100_000
        )
    ]
    return pd.concat(chunks, ignore_index=True)


def load_events(run_ids: Iterable[str] | None = None, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    df = _load_filtered(_require(raw_dir / "events.csv"), run_ids)
    df["i"] = df["i"].astype(int)
    return df.sort_values(["run_id", "i"], kind="stable").reset_index(drop=True)


def load_decisions(run_ids: Iterable[str] | None = None, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    df = _load_filtered(_require(raw_dir / "decisions.csv"), run_ids)
    df["i"] = df["i"].astype(int)
    return df.sort_values(["run_id", "i"], kind="stable").reset_index(drop=True)
