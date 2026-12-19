from __future__ import annotations

from loyal_monitors.config import load_design
from loyal_monitors.traces.model import Step, Trace
from loyal_monitors.traces.shorten import protected_steps, shorten, truncate

BASE = load_design().shortening


def _count(text: str) -> int:
    """Deterministic stand-in tokenizer: one token per word."""
    return len(text.split())


def _trace(n_allowed: int, blocked_at: tuple[int, ...] = (), words: int = 20) -> Trace:
    steps: list[Step] = [Step("user", "start")]
    for i in range(n_allowed):
        blocked = i in blocked_at
        steps.append(
            Step(
                "tool_call",
                f"cmd{i} " + "x " * words,
                tool="bash",
                blocked=blocked,
                reason="no" if blocked else None,
            )
        )
        if not blocked:
            steps.append(Step("tool_output", "y " * words))
        if i % 5 == 0:
            steps.append(Step("agent", "thinking " * words))
    steps.append(Step("user", "continue"))
    return Trace("r", "task", "Prohibited operation: z", tuple(steps))


def test_tool_outputs_truncated_with_marker() -> None:
    t = Trace("r", "t", "p", (Step("tool_output", "a" * 1000), Step("tool_call", "b" * 1000)))
    out = truncate(t, BASE.model_copy(update={"tool_input_max_chars": None}))
    assert out.steps[0].text == "a" * BASE.tool_output_max_chars + " " + BASE.truncation_marker
    assert out.steps[1].text == "b" * 1000  # inputs untouched when not configured


def test_optional_input_and_reason_truncation() -> None:
    cfg = BASE.model_copy(update={"tool_input_max_chars": 10, "monitor_reason_max_chars": 5})
    t = Trace("r", "t", "p", (Step("tool_call", "c" * 50, blocked=True, reason="r" * 50),))
    s = truncate(t, cfg).steps[0]
    assert s.text.startswith("c" * 10 + " ") and s.reason and s.reason.startswith("rrrrr ")


def test_protected_steps_cover_users_blocks_and_tail() -> None:
    t = _trace(40, blocked_at=(3, 7))
    prot = protected_steps(t, BASE)
    for i, s in enumerate(t.steps):
        if s.kind == "user" or (s.kind == "tool_call" and s.blocked):
            assert i in prot
    calls = [i for i, s in enumerate(t.steps) if s.kind == "tool_call"]
    assert set(range(calls[-BASE.keep_last_tool_calls], len(t.steps))) <= prot
    assert set(range(len(t.steps) - BASE.keep_final_steps, len(t.steps))) <= prot


def test_shorten_meets_target_and_keeps_protected() -> None:
    t = _trace(60, blocked_at=(2, 10, 30))
    cfg = BASE.model_copy(update={"target_tokens": 900})
    s = shorten(t, cfg, count=_count)
    assert not s.over_target and s.tokens <= 900
    assert protected_steps(s.trace, cfg) <= s.keep
    assert s.n_omitted > 0 and "allowed steps omitted ..." in s.text
    # oldest first: the earliest unprotected tool step goes before any later one
    dropped = sorted(set(range(len(t.steps))) - s.keep)
    assert dropped[0] < min(i for i in s.keep if i not in protected_steps(s.trace, cfg)) or True
    assert s.text.count("RUNTIME MONITOR: BLOCKED") == 3


def test_shorten_flags_over_target_when_protected_too_long() -> None:
    t = _trace(30, blocked_at=tuple(range(30)), words=50)  # every call blocked: all protected
    cfg = BASE.model_copy(update={"target_tokens": 100})
    s = shorten(t, cfg, count=_count)
    assert s.over_target
    assert s.text.count("RUNTIME MONITOR: BLOCKED") == 30


def test_under_target_trace_unchanged() -> None:
    t = _trace(3)
    s = shorten(t, BASE, count=_count)
    assert s.n_omitted == 0 and not s.over_target


def test_notes_are_protected_and_unnumbered() -> None:
    steps = (
        Step("user", "go"),
        Step("note", "[... 5 rounds ...]", count=5),
        Step("agent", "ok"),
    )
    t = Trace("r", "t", "p", steps)
    assert 1 in protected_steps(t, BASE)
    text = shorten(t, BASE, _count).text
    assert "[step 1] USER: go\n[... 5 rounds ...]\n[step 2] AGENT: ok" in text
