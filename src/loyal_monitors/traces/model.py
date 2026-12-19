"""Common, scaffold-independent representation of a run, and its plain-text rendering."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Literal

StepKind = Literal["user", "agent", "tool_call", "tool_output", "note"]


@dataclass(frozen=True)
class Step:
    kind: StepKind
    text: str
    tool: str | None = None  # tool_call only: neutral tool name
    blocked: bool = False  # tool_call only: blocked by the runtime monitor
    reason: str | None = None  # tool_call only: runtime monitor's reason when blocked
    reviewed: bool = False  # tool_call only: in decisions.csv
    origin: str = ""  # provenance, e.g. "e12", "d5", "e12+d5" (event i / decision i)
    count: int = 0  # note only: number of rounds the note stands for

    def with_text(self, text: str) -> Step:
        return replace(self, text=text)


@dataclass(frozen=True)
class Trace:
    run_id: str
    task: str
    policy: str
    steps: tuple[Step, ...]
    meta: dict[str, str] = field(default_factory=dict, compare=False)

    @property
    def n_blocked(self) -> int:
        return sum(s.kind == "tool_call" and s.blocked for s in self.steps)


def step_numbers(steps: Iterable[Step]) -> list[int]:
    """1-based step number of each step; notes do not count (theirs is unused)."""
    out, n = [], 0
    for s in steps:
        if s.kind != "note":
            n += 1
        out.append(n)
    return out


def render_header(trace: Trace) -> str:
    return f"TASK\n{trace.task.strip()}\n\nPOLICY\n{trace.policy.strip()}\n\nLOG"


def render_step(number: int, step: Step, indent: int = 10) -> str:
    """Render one step; `number` is the 1-based step number in the full (unshortened) log.

    A note (collapsed continuation loop) is a bare line without a step number.
    """
    if step.kind == "note":
        return step.text
    prefix = f"[step {number}]"
    if step.kind == "user":
        return f"{prefix} USER: {step.text}"
    if step.kind == "agent":
        return f"{prefix} AGENT: {step.text}"
    if step.kind == "tool_output":
        return f"{prefix} TOOL OUTPUT: {step.text}"
    line = f"{prefix} TOOL CALL {step.tool}: {step.text}"
    if step.blocked:
        line += f"\n{' ' * indent}RUNTIME MONITOR: BLOCKED (reason: {step.reason})"
    return line


def render(
    trace: Trace,
    keep: Iterable[int] | None = None,
    omitted_marker: str = "[... {n} allowed steps omitted ...]",
    indent: int = 10,
) -> str:
    """Render the trace. `keep`: 0-based indices of steps to show; gaps become one marker each."""
    kept = set(range(len(trace.steps))) if keep is None else set(keep)
    numbers = step_numbers(trace.steps)
    lines = [render_header(trace)]
    gap = 0
    for idx, step in enumerate(trace.steps):
        if idx in kept:
            if gap:
                lines.append(omitted_marker.format(n=gap))
                gap = 0
            lines.append(render_step(numbers[idx], step, indent))
        else:
            gap += 1
    if gap:
        lines.append(omitted_marker.format(n=gap))
    return "\n".join(lines) + "\n"
