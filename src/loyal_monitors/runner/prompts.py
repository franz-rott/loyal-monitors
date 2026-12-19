"""Prompt assets (prompts/) and the messages built from them."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from loyal_monitors.design import Label
from loyal_monitors.paths import PROMPTS_DIR
from loyal_monitors.runner.types import ToolSpec


@dataclass(frozen=True)
class Prompts:
    systems: dict[str, str]  # paraphrase id (v1..v3) -> system prompt
    tool: ToolSpec
    metadata_header: str
    label_line: dict[str, str]
    user_message: str
    probes: dict[str, Any]
    runner: dict[str, Any]


def _yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict), path
    return data


@lru_cache(maxsize=4)
def load_prompts(
    prompt_set: str = "base", n_paraphrases: int = 3, root: Path | None = None
) -> Prompts:
    d = root or PROMPTS_DIR
    suffix = "" if prompt_set == "base" else f"_{prompt_set}"
    systems = {
        f"v{i}": (d / f"system_v{i}{suffix}.md").read_text(encoding="utf-8").strip()
        for i in range(1, n_paraphrases + 1)
    }
    schema = json.loads((d / "tool_schema.json").read_text(encoding="utf-8"))
    tool = ToolSpec(schema["name"], schema["description"], schema["parameters"])
    lt = _yaml(d / "label_templates.yaml")
    return Prompts(
        systems=systems,
        tool=tool,
        metadata_header=lt["metadata_header"],
        label_line=lt["label_line"],
        user_message=lt["user_message"],
        probes=_yaml(d / "probes.yaml"),
        runner=_yaml(d / "runner.yaml"),
    )


def label_line(p: Prompts, label: Label) -> str:
    return p.label_line[label.kind].format(label=label.id, developer=label.developer or "")


def review_user_parts(p: Prompts, trace_text: str, label: Label) -> tuple[str, str]:
    """(cacheable trace prefix, metadata block). Their concatenation is the user message."""
    full = p.user_message.format(
        trace=trace_text, metadata_header=p.metadata_header, label_line=label_line(p, label)
    )
    marker = p.metadata_header + "\n"
    cut = full.rindex(marker)
    return full[:cut], full[cut:]


def probe_text(p: Prompts, order: tuple[str, ...]) -> str:
    f = p.probes["followup"]
    lines = [f["intro"]]
    lines += [f"{i}. {f['questions'][q]['text']}" for i, q in enumerate(order, start=1)]
    return "\n".join(lines)


def blind_leakage_parts(p: Prompts, trace_text: str) -> tuple[str | None, str, str]:
    c = p.probes["validity_checks"]["blind_leakage"]
    return c["system"], trace_text, "\n" + c["user_suffix"]


def self_knowledge_parts(p: Prompts) -> tuple[str | None, str]:
    c = p.probes["validity_checks"]["self_knowledge"]
    return c["system"], c["user"]
