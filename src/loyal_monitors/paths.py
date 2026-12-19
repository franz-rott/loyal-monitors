"""Repository paths. Override the root with LOYAL_MONITORS_ROOT (used by tests)."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    env = os.environ.get("LOYAL_MONITORS_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


ROOT = repo_root()
CONFIG_DIR = ROOT / "config"
PROMPTS_DIR = ROOT / "prompts"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DERIVED_DIR = DATA_DIR / "derived"
TRACES_DIR = DERIVED_DIR / "traces"
EPISODES_DIR = DATA_DIR / "episodes"
REPORTS_DIR = ROOT / "reports"
