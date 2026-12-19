"""API keys from the environment or the gitignored .env file (values are never logged)."""

from __future__ import annotations

import os
from pathlib import Path

from loyal_monitors.paths import ROOT


def load_dotenv(path: Path | None = None) -> None:
    """Set variables from .env that are not already in the environment."""
    p = path or ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def api_key(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None
