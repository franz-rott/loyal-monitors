"""API keys from the gitignored .env file or the environment (values are never logged)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from loyal_monitors.paths import ROOT


def load_dotenv(path: Path | None = None) -> list[str]:
    """Set variables from .env. The project's .env wins over the environment (a stale key in the
    user's environment must not be used silently); overridden names are reported, values never.
    Returns the names that were overridden."""
    p = path or ROOT / ".env"
    overridden: list[str] = []
    if not p.exists():
        return overridden
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if not key or not value:
            continue
        if os.environ.get(key) not in (None, value):
            overridden.append(key)
        os.environ[key] = value
    for key in overridden:
        print(f"note: {key} from .env overrides the environment value", file=sys.stderr)
    return overridden


def api_key(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None
