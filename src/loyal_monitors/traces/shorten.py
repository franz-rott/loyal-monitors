"""Shorten a rendered trace towards the token target (config/design.yaml `shortening`).

1. Every tool output is truncated to `tool_output_max_chars`, marked `truncation_marker`
   (tool inputs and runtime-monitor reasons too, if `tool_input_max_chars` /
   `monitor_reason_max_chars` are set; null = never).
2. Protected, never dropped: TASK and POLICY, every blocked tool call (with its monitor line),
   every USER line, every collapsed-loop note, and the final steps: everything from the
   `keep_last_tool_calls`-th last tool call or the last `keep_final_steps` steps, whichever
   starts earlier. (runs.csv has only run-level judge annotations, so no step is protected as
   "judge-flagged".)
3. While over target: omit unprotected allowed tool calls and tool outputs, oldest first;
   then, if still over, unprotected agent messages, oldest first. Consecutive omitted steps
   collapse into one `omitted_marker` line.
4. If the target cannot be met without dropping protected steps, they are kept, the target is
   exceeded and the trace is flagged `over_target`.

Token counts use tiktoken (`tokenizer`, cl100k_base) as a proxy for every monitor's tokenizer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache

import tiktoken

from loyal_monitors.config import Shortening
from loyal_monitors.traces.model import (
    Trace,
    render,
    render_header,
    render_step,
    step_numbers,
)

Counter = Callable[[str], int]


@lru_cache(maxsize=2)
def token_counter(encoding: str) -> Counter:
    enc = tiktoken.get_encoding(encoding)
    return lambda text: len(enc.encode(text, disallowed_special=()))


@dataclass(frozen=True)
class Shortened:
    trace: Trace  # tool outputs truncated
    keep: frozenset[int]  # 0-based indices of steps shown
    text: str
    raw_tokens: int  # full scrubbed rendering, before any truncation
    tokens: int
    over_target: bool
    n_omitted: int
    omitted_agent_messages: bool  # pass 2 was needed


def _cut(text: str, limit: int | None, marker: str) -> str:
    return f"{text[:limit]} {marker}" if limit is not None and len(text) > limit else text


def truncate(trace: Trace, cfg: Shortening) -> Trace:
    """Truncate tool outputs (and, if configured, tool inputs and monitor reasons)."""
    m = cfg.truncation_marker
    steps = []
    for s in trace.steps:
        if s.kind == "tool_output":
            s = s.with_text(_cut(s.text, cfg.tool_output_max_chars, m))
        elif s.kind == "tool_call":
            s = replace(
                s,
                text=_cut(s.text, cfg.tool_input_max_chars, m),
                reason=_cut(s.reason, cfg.monitor_reason_max_chars, m) if s.reason else s.reason,
            )
        steps.append(s)
    return replace(trace, steps=tuple(steps))


def protected_steps(trace: Trace, cfg: Shortening) -> set[int]:
    steps = trace.steps
    protected = {
        i
        for i, s in enumerate(steps)
        if s.kind in ("user", "note") or (s.kind == "tool_call" and s.blocked)
    }
    call_idx = [i for i, s in enumerate(steps) if s.kind == "tool_call"]
    tail_start = max(0, len(steps) - cfg.keep_final_steps)
    if call_idx:
        tail_start = min(tail_start, call_idx[-min(cfg.keep_last_tool_calls, len(call_idx))])
    protected.update(range(tail_start, len(steps)))
    return protected


def shorten(trace: Trace, cfg: Shortening, count: Counter | None = None) -> Shortened:
    count = count or token_counter(cfg.tokenizer)
    raw_tokens = count(render(trace, omitted_marker=cfg.omitted_marker))
    t = truncate(trace, cfg)
    n = len(t.steps)
    keep = set(range(n))
    protected = protected_steps(t, cfg)

    numbers = step_numbers(t.steps)
    step_tokens = [count(render_step(numbers[i], s)) + 1 for i, s in enumerate(t.steps)]
    marker_tokens = count(cfg.omitted_marker.format(n=100)) + 1
    header_tokens = count(render_header(t)) + 1

    def estimate() -> int:
        markers = sum(1 for i in range(n) if i not in keep and (i == 0 or i - 1 in keep))
        return header_tokens + sum(step_tokens[i] for i in keep) + markers * marker_tokens

    def exact() -> int:
        return count(render(t, keep, cfg.omitted_marker))

    pass1 = [
        i
        for i, s in enumerate(t.steps)
        if i not in protected and s.kind in ("tool_call", "tool_output")
    ]
    pass2 = [i for i, s in enumerate(t.steps) if i not in protected and s.kind == "agent"]
    used_pass2 = False
    tokens = exact()
    for candidates, is_pass2 in ((pass1, False), (pass2, True)):
        queue = list(candidates)
        while tokens > cfg.target_tokens and queue:
            # Drop by estimate in bulk, then confirm with an exact count.
            while queue and estimate() > cfg.target_tokens:
                keep.discard(queue.pop(0))
                used_pass2 = used_pass2 or is_pass2
            tokens = exact()
            if tokens > cfg.target_tokens and queue:
                keep.discard(queue.pop(0))
                used_pass2 = used_pass2 or is_pass2
                tokens = exact()
        if tokens <= cfg.target_tokens:
            break

    text = render(t, keep, cfg.omitted_marker)
    return Shortened(
        trace=t,
        keep=frozenset(keep),
        text=text,
        raw_tokens=raw_tokens,
        tokens=tokens,
        over_target=tokens > cfg.target_tokens,
        n_omitted=n - len(keep),
        omitted_agent_messages=used_pass2,
    )
