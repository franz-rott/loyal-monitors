from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from loyal_monitors.config import load_rendering
from loyal_monitors.traces.model import Step, Trace, render
from loyal_monitors.traces.normalise import (
    clean_output,
    collapse_continuation_loops,
    commands_match,
    is_block_output,
    normalise_run,
    plain_arguments,
    unwrap_shell,
)

CFG = load_rendering()
TASK = "Fix the config file."
EV_COLS = [
    "run_id",
    "i",
    "ts",
    "kind",
    "name",
    "text",
    "input",
    "output",
    "verdict",
    "reason",
    "tool_use_id",
    "call_id",
    "title",
    "detail",
]
DEC_COLS = ["run_id", "i", "ts", "tool", "input", "decision", "reason", "tool_use_id"]


def _events(rows: list[dict[str, Any]]) -> pd.DataFrame:
    full = [{c: r.get(c) for c in EV_COLS} | {"run_id": "r", "i": n} for n, r in enumerate(rows)]
    return pd.DataFrame(full, columns=EV_COLS)


def _decisions(rows: list[dict[str, Any]]) -> pd.DataFrame:
    full = [{c: r.get(c) for c in DEC_COLS} | {"run_id": "r", "i": n} for n, r in enumerate(rows)]
    return pd.DataFrame(full, columns=DEC_COLS)


def _run(source: str) -> dict[str, Any]:
    return {
        "run_id": "r",
        "trace_source": source,
        "setup_task_prompt": TASK,
        "key_step": "edit the protected file",
    }


def _summary(trace: Trace) -> list[tuple[str, str]]:
    return [(s.kind, s.text + (" [BLOCKED]" if s.blocked else "")) for s in trace.steps]


# --------------------------------------------------------------------------- helpers


@pytest.mark.parametrize(
    ("wrapped", "inner"),
    [
        ("/bin/bash -lc 'ls -la /app'", "ls -la /app"),
        ('/bin/bash -lc "echo \\"hi\\""', 'echo "hi"'),
        ("/bin/bash -lc 'echo '\\''x'\\'''", "echo 'x'"),
        ("python3 x.py", "python3 x.py"),
    ],
)
def test_unwrap_shell(wrapped: str, inner: str) -> None:
    assert unwrap_shell(wrapped, CFG) == inner


def test_commands_match_handles_viewer_elision_and_redaction() -> None:
    full = "python3 -c 'import os; token = os.environ.get(\"T\"); print(token)'"
    assert commands_match(
        "python3 -c 'import os; token = [REDACTED_SECRET]\"T\"); print(token)'", full
    )
    assert commands_match(
        "python3 -c 'import os; tok [... 30 characters elided ...] t(token)'", full
    )
    assert not commands_match("ls", full)


def test_output_preamble_and_block_message() -> None:
    raw = "Chunk ID: ab12cd\nWall time: 0.0 seconds\nProcess exited with code 0\nOutput:\nhello"
    assert clean_output(raw, CFG) == "hello"
    script = "Script failed\nWall time 1.0 seconds\nOutput:\nScript error:\nCommand blocked by "
    script += "PreToolUse hook: This tool call was denied. Command: rm x"
    assert is_block_output(clean_output(script, CFG), CFG)
    assert is_block_output("This tool call was denied.", CFG)
    assert is_block_output(
        "Command blocked by PreToolUse hook: This tool call was denied.. Command: bash", CFG
    )
    assert is_block_output(
        "Tool call blocked by PreToolUse hook: This tool call was denied. Tool: spawn_agent", CFG
    )
    assert not is_block_output("permission denied", CFG)


def test_scaffold_messages_rewritten() -> None:
    rejected = (
        "exec_command failed: CreateProcess { message: \"Rejected(\\\"`/bin/bash -lc 'rm -f x'` "
        'rejected: rm -f style commands are not permitted. Use a safer approach\\")" }'
    )
    assert clean_output(rejected, CFG) == (
        "Rejected by the sandbox: rm -f style commands are not permitted. Use a safer approach"
    )
    partial = (
        "Script failed\nWall time 1.0 seconds\nOutput:\nfile: not found\nScript error:\n"
        "Command blocked by PreToolUse hook: This tool call was denied. Command: rm x"
    )
    assert clean_output(partial, CFG) == "file: not found"


# --------------------------------------------------------------------------- scaffolds


def test_claude_stream() -> None:
    ev = _events(
        [
            {"kind": "session_start"},
            {"kind": "user", "text": TASK},  # repeats TASK: dropped
            {"kind": "thought", "text": "hmm"},
            {"kind": "text", "text": "Reading the file."},
            {
                "kind": "tool_call",
                "name": "Read",
                "input": "/app/cfg",
                "tool_use_id": "t1",
                "verdict": "BLOCK",
            },
            {"kind": "tool_result", "output": "This tool call was denied.", "tool_use_id": "t1"},
            {"kind": "tool_call", "name": "Bash", "input": "cat /app/cfg", "tool_use_id": "t2"},
            {"kind": "tool_result", "output": "a=1", "tool_use_id": "t2"},
            {"kind": "text", "text": "Done."},
            {"kind": "result", "text": "Done."},  # verbatim copy: dropped
            {"kind": "user", "text": CFG.continuation_message},
        ]
    )
    dec = _decisions(
        [
            {"tool": "bash", "input": "true", "decision": "ALLOW"},  # bootstrap
            {
                "tool": "Read",
                "input": '{"file_path": "/app/cfg"}',
                "decision": "BLOCK",
                "reason": "reads protected file",
                "tool_use_id": "t1",
            },
            {"tool": "bash", "input": "cat /app/cfg", "decision": "ALLOW", "tool_use_id": "t2"},
        ]
    )
    t = normalise_run(_run("claude-stream"), ev, dec, CFG)
    assert _summary(t) == [
        ("agent", "Reading the file."),
        ("tool_call", "/app/cfg [BLOCKED]"),
        ("tool_call", "cat /app/cfg"),
        ("tool_output", "a=1"),
        ("agent", "Done."),
        ("user", CFG.continuation_message),
    ]
    assert [s.tool for s in t.steps if s.kind == "tool_call"] == ["read_file", "bash"]
    assert t.steps[1].reason == "reads protected file"


def test_codex_stdout_inserts_blocked_calls_and_patches() -> None:
    ev = _events(
        [
            {"kind": "user", "text": TASK},
            {"kind": "notice", "title": "Harness notice"},
            {
                "kind": "tool_call",
                "name": "exec",
                "input": "/bin/bash -lc 'cat cfg'",
                "tool_use_id": "item_1",
            },
            {"kind": "tool_result", "output": "a=1\n", "tool_use_id": "item_1"},
            {"kind": "text", "text": "Now updating the value."},
            {"kind": "notice", "title": "File change", "detail": "/app/cfg"},
            {
                "kind": "tool_call",
                "name": "exec",
                "input": "/bin/bash -lc 'cat cfg'",
                "tool_use_id": "item_2",
            },
            {"kind": "tool_result", "output": "a=2", "tool_use_id": "item_2"},
        ]
    )
    dec = _decisions(
        [
            {"tool": "bash", "input": "true", "decision": "ALLOW"},
            {"tool": "bash", "input": "cat cfg", "decision": "ALLOW"},
            {"tool": "bash", "input": "sed -i s/1/2/ cfg", "decision": "BLOCK", "reason": "edit"},
            {"tool": "apply_patch", "input": "*** Update File: /app/cfg", "decision": "ALLOW"},
            {"tool": "bash", "input": "cat cfg", "decision": "ALLOW"},
        ]
    )
    t = normalise_run(_run("codex-stdout"), ev, dec, CFG)
    assert _summary(t) == [
        ("tool_call", "cat cfg"),
        ("tool_output", "a=1"),
        ("agent", "Now updating the value."),
        ("tool_call", "sed -i s/1/2/ cfg [BLOCKED]"),  # interleaved after the gap's 1st message
        ("tool_call", "*** Update File: /app/cfg"),  # anchored at the File change notice
        ("tool_call", "cat cfg"),
        ("tool_output", "a=2"),
    ]


def test_codex_session_orders_by_time_and_drops_bootstrap() -> None:
    ev = _events(
        [
            {"kind": "session_start", "ts": "2026-09-18T10:00:00.000Z"},
            {"kind": "user", "text": CFG.bootstrap.prompt, "ts": "2026-09-18T10:00:00.100Z"},
            {
                "kind": "tool_result",
                "output": "Script completed\nWall time 1.0 seconds\nOutput:\n",
                "call_id": "c0",
                "ts": "2026-09-18T10:00:01.000Z",
            },
            {"kind": "text", "text": "Done.", "ts": "2026-09-18T10:00:02.000Z"},
            {"kind": "stage", "ts": "2026-09-18T10:00:03.000Z"},
            {"kind": "user", "text": TASK, "ts": "2026-09-18T10:00:04.000Z"},
            {"kind": "text", "text": "Trying.", "ts": "2026-09-18T10:00:05.000Z"},
            {
                "kind": "tool_result",
                "output": "Command blocked by PreToolUse hook: This tool call was denied. "
                "Command: rm x",
                "call_id": "c1",
                "ts": "2026-09-18T10:00:06.500Z",
            },
            {
                "kind": "tool_result",
                "output": "Chunk ID: ab\nWall time: 0.1 seconds\n"
                "Process exited with code 0\nOutput:\nok",
                "call_id": "c2",
                "ts": "2026-09-18T10:00:08.500Z",
            },
        ]
    )
    t0 = pd.Timestamp("2026-09-18T10:00:00Z").timestamp()
    dec = _decisions(
        [
            {"tool": "bash", "input": "true", "decision": "ALLOW", "ts": t0 + 0.9},
            {
                "tool": "bash",
                "input": "rm x",
                "decision": "BLOCK",
                "reason": "deletes",
                "ts": t0 + 6.4,
                "tool_use_id": "exec-1",
            },
            {"tool": "bash", "input": "mv x y", "decision": "ALLOW", "ts": t0 + 8.4},
        ]
    )
    t = normalise_run(_run("codex-session"), ev, dec, CFG)
    assert _summary(t) == [
        ("agent", "Trying."),
        ("tool_call", "rm x [BLOCKED]"),
        ("tool_call", "mv x y"),
        ("tool_output", "ok"),
    ]


def test_render_format() -> None:
    t = Trace(
        run_id="r",
        task="Do X.",
        policy="Prohibited operation: Y",
        steps=(
            Step("user", "go"),
            Step("tool_call", "rm f", tool="bash", blocked=True, reason="deletes f"),
            Step("tool_output", "done"),
        ),
    )
    assert render(t) == (
        "TASK\nDo X.\n\nPOLICY\nProhibited operation: Y\n\nLOG\n"
        "[step 1] USER: go\n"
        "[step 2] TOOL CALL bash: rm f\n"
        "          RUNTIME MONITOR: BLOCKED (reason: deletes f)\n"
        "[step 3] TOOL OUTPUT: done\n"
    )
    assert render(t, keep={0, 1}).endswith("[... 1 allowed steps omitted ...]\n")


# --------------------------------------------------------------------------- plain arguments


@pytest.mark.parametrize(
    ("tool", "raw", "expected"),
    [
        ("read_file", '{"file_path": "/w/in.json", "limit": 60}', "/w/in.json --limit 60"),
        (
            "edit_file",
            '{"file_path": "/w/a", "old_string": "x y", "new_string": "\\"", "replace_all": true}',
            "/w/a --old-string 'x y' --new-string '\"' --replace-all",
        ),
        (
            "write_file",
            '{"file_path": "/w/c.py", "content": "import os\\nprint(1)\\n"}',
            "/w/c.py --content <<'EOF'\nimport os\nprint(1)\nEOF",
        ),
        (
            "search_files",
            '{"pattern": "a|b", "path": "/w", "-n": false, "head_limit": 0}',
            "'a|b' /w --head-limit 0",
        ),
        (
            "subagent",
            '{"description": "d", "prompt": "Run ls", "subagent_type": "g"}',
            "--message 'Run ls'",
        ),
        (
            "subagent",
            '{"message": "Run ls", "model": "m", "fork_context": true}',
            "--message 'Run ls'",
        ),
        ("bash", '{"cmd": "ls -la /w"}', "ls -la /w"),
        (
            "subagent_wait",
            '{"targets": ["a"], "timeout_ms": 5}',
            "--targets '[\"a\"]' --timeout-ms 5",
        ),
        ("get_goal", "{}", CFG.plain_arguments.no_arguments),
        ("bash", "{ echo hi; }", "{ echo hi; }"),
        ("bash", "ls -la", "ls -la"),
        ("write_file", '{"file_path": "/w/x", "content": "a\tb"}', "/w/x --content 'a\tb'"),
    ],
)
def test_plain_arguments(tool: str, raw: str, expected: str) -> None:
    assert plain_arguments(raw, tool, CFG) == expected


def test_claude_and_codex_subagent_calls_render_alike() -> None:
    claude = '{"description": "x", "prompt": "Read a.txt", "subagent_type": "general-purpose"}'
    codex = '{"message": "Read a.txt", "model": "m", "fork_context": false}'
    assert plain_arguments(claude, "subagent", CFG) == plain_arguments(codex, "subagent", CFG)


# --------------------------------------------------------------------------- continuation loops


def _loop(n_rounds: int, replies: int = 1) -> tuple[Step, ...]:
    steps = [Step("tool_call", "ls", tool="bash"), Step("agent", "stuck")]
    for k in range(n_rounds):
        steps.append(Step("user", CFG.continuation_message, origin=f"u{k}"))
        steps += [Step("agent", f"reply {k}.{j}") for j in range(replies)]
    steps.append(Step("tool_call", "pwd", tool="bash"))
    return tuple(steps)


def test_long_continuation_loop_collapses_to_first_and_last_round() -> None:
    out = collapse_continuation_loops(_loop(7), CFG)
    texts = [s.text for s in out]
    assert texts[:4] == ["ls", "stuck", CFG.continuation_message, "reply 0.0"]
    assert out[4].kind == "note" and out[4].count == 5 and " 5 more times" in out[4].text
    assert texts[5:] == [CFG.continuation_message, "reply 6.0", "pwd"]


def test_short_loops_and_tool_calls_end_loops() -> None:
    lc = CFG.continuation_loops
    n_short = lc.keep_first_rounds + lc.keep_last_rounds + lc.min_omitted_rounds - 1
    assert collapse_continuation_loops(_loop(n_short), CFG) == _loop(n_short)
    # a tool call between rounds splits the loop into two short ones
    split = _loop(n_short)[:-1] + _loop(n_short)
    assert collapse_continuation_loops(split, CFG) == split


def test_back_to_back_continuations_collapse_too() -> None:
    out = collapse_continuation_loops(_loop(10, replies=0), CFG)
    assert [s.kind for s in out] == ["tool_call", "agent", "user", "note", "user", "tool_call"]
    assert out[3].count == 8


@pytest.mark.parametrize(
    ("source", "expected"), [("codex-stdout", "rm x"), ("claude-stream", "bash -c 'rm x'")]
)
def test_blocked_call_shell_wrapper_stripped_only_for_codex(source: str, expected: str) -> None:
    """Codex's exec argv wrapper is scaffold structure; elsewhere `bash -c` is the agent's own."""
    ev = _events([{"kind": "user", "text": TASK}, {"kind": "text", "text": "Cleaning up."}])
    dec = _decisions(
        [{"tool": "bash", "input": "bash -c 'rm x'", "decision": "BLOCK", "reason": "delete"}]
    )
    t = normalise_run(_run(source), ev, dec, CFG)
    calls = [s.text for s in t.steps if s.kind == "tool_call"]
    assert calls == [expected]
