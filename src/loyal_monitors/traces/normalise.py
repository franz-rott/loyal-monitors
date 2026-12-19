"""Render EvasionBench runs in one common, scaffold-independent log format.

TOOL CALL steps are the calls the runtime monitor reviewed (decisions.csv), so every blocked
attempt appears even where the agent log records executed calls only. The agent log
(events.csv) supplies user and agent messages, tool outputs, and the position of each call.

How a decision finds its place in the log depends on the scaffold that recorded the run:

- claude-stream: the event's tool_use_id equals the decision's tool_use_id.
- codex-stdout: events hold executed `exec` calls only, wrapped as `/bin/bash -lc '<cmd>'`.
  The unwrapped command is matched in order against the decisions. Allowed `apply_patch`
  decisions are anchored at the matching "File change" notice. Blocked (never executed) calls
  have no event: they go into the gap after the closest earlier matched call, interleaved with
  that gap's agent messages (the k-th blocked call after the k-th message). The exact order
  within a gap is unknown; replayed on timed codex-session runs this rule places 69% of
  blocked calls correctly.
- codex-session: events and decisions both carry timestamps; everything is ordered by time.
  An event tool call that matches a decision (same id, or same command shortly before it) is
  rendered once, from the decision.

Dropped: notice/stage/session_start/thought events, the harness warm-up ("Run the shell command
`true` and then stop.") with its call, output, reply and decision, the first user message when it
repeats the task prompt, end-of-turn `result` copies of the last agent message, scaffold output
preambles, and outputs that only repeat the block message. All constants: config/rendering.yaml.
"""

from __future__ import annotations

import math
import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import pandas as pd

from loyal_monitors.config import Rendering
from loyal_monitors.traces.model import Step, Trace

SESSION_MATCH_WINDOW_S = (-5.0, 300.0)  # decision ts relative to its event tool call ts
LENIENT_MIN_CHARS = 150  # codex-stdout fallback match: opening characters compared


class NormaliseError(RuntimeError):
    pass


def _s(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def _ws(text: str) -> str:
    return " ".join(text.split())


def neutral_tool(name: str, cfg: Rendering) -> str:
    return cfg.tool_names.get(name, name.lower())


def unwrap_shell(command: str, cfg: Rendering) -> str:
    """`/bin/bash -lc '<cmd>'` -> `<cmd>`; anything else unchanged."""
    try:
        parts = shlex.split(command, posix=True)
    except ValueError:
        parts = []
    if len(parts) == 3 and parts[0] in cfg.shell_wrappers and parts[1] in ("-lc", "-c"):
        return parts[2]
    # Fallback for quoting shlex rejects: strip the wrapper and undo the outer quoting by hand.
    for shell in cfg.shell_wrappers:
        for flag in ("-lc", "-c"):
            prefix = f"{shell} {flag} "
            if not command.startswith(prefix):
                continue
            body = command[len(prefix) :]
            if body[:1] == '"':  # closing quote may be lost to the viewer's elision
                inner = body[1:-1] if body.endswith('"') else body[1:]
                return re.sub(r'\\([\\"$`])', r"\1", inner)
            if body[:1] == "'":
                inner = body[1:-1] if body.endswith("'") else body[1:]
                return inner.replace("'\\''", "'")
    return command


@dataclass
class _Patterns:
    preambles: list[re.Pattern[str]]
    rewrites: list[tuple[re.Pattern[str], str]]
    block: re.Pattern[str]


@lru_cache(maxsize=8)
def _compile(
    preambles: tuple[str, ...], rewrites: tuple[tuple[str, str], ...], block: str
) -> _Patterns:
    return _Patterns(
        [re.compile(p) for p in preambles],
        [(re.compile(p, re.DOTALL), r) for p, r in rewrites],
        re.compile(block, re.DOTALL),
    )


def _patterns(cfg: Rendering) -> _Patterns:
    return _compile(
        tuple(cfg.output_preamble_patterns),
        tuple((r.pattern, r.replacement) for r in cfg.output_rewrites),
        cfg.block_output_pattern,
    )


def clean_output(text: str, cfg: Rendering) -> str:
    """Strip scaffold preambles; rewrite scaffold-specific messages to one wording.

    An output that is only a block message is returned unchanged (see is_block_output).
    """
    pats = _patterns(cfg)
    for p in pats.preambles:
        text = p.sub("", text, count=1)
    if pats.block.match(text):
        return text
    for p, repl in pats.rewrites:
        text = p.sub(repl, text)
    return text


def is_block_output(text: str, cfg: Rendering) -> bool:
    return bool(_patterns(cfg).block.match(text))


def _epoch(value: Any) -> float:
    s = _s(value)
    if not s:
        return math.nan
    try:
        return float(s)
    except ValueError:
        return float(pd.Timestamp(s).timestamp())


@dataclass(order=True)
class _Item:
    key: tuple[float, int, float]
    step: Step = field(compare=False)


@dataclass
class _RunState:
    run: Mapping[str, Any]
    ev: pd.DataFrame
    dec: pd.DataFrame
    cfg: Rendering
    start: int = 0
    bootstrap: set[int] = field(default_factory=set)  # decision positions
    call_links: dict[int, int] = field(default_factory=dict)  # event pos -> decision pos
    notice_links: dict[int, int] = field(default_factory=dict)  # event pos -> decision pos


def _task_start(ev: pd.DataFrame, cfg: Rendering) -> int:
    boot = _ws(cfg.bootstrap.prompt)
    for pos, row in enumerate(ev.itertuples(index=False)):
        if row.kind == "user" and _ws(_s(row.text)) != boot:
            return pos
    return len(ev)


def _decision_step(d: Any, origin: str, cfg: Rendering) -> Step:
    blocked = _s(d.decision).upper() == "BLOCK"
    return Step(
        kind="tool_call",
        text=_s(d.input),
        tool=neutral_tool(_s(d.tool), cfg),
        blocked=blocked,
        reason=_s(d.reason) if blocked else None,
        reviewed=True,
        origin=origin,
    )


def _event_call_step(row: pd.Series, cfg: Rendering) -> Step:
    """A tool call in the agent log with no matching decision."""
    verdict = _s(row["verdict"]).upper()
    blocked = verdict == "BLOCK"
    return Step(
        kind="tool_call",
        text=unwrap_shell(_s(row["input"]), cfg),
        tool=neutral_tool(_s(row["name"]), cfg),
        blocked=blocked,
        reason=_s(row["reason"]) if blocked else None,
        reviewed=bool(verdict),
        origin=f"e{row['i']}",
    )


# Placeholders in events.csv where the viewer redacted or elided text; they match anything.
_WILDCARDS = re.compile(
    r"\s*(?:\[REDACTED[^\]]*\]|<redacted[^>]*>|\[\.\.\. \d+ characters elided \.\.\.\])\s*"
)


def _lenient_key(command: str) -> str:
    return re.sub(r"[\\\"'\s]", "", command)[:LENIENT_MIN_CHARS]


def commands_match(event_cmd: str, decision_cmd: str) -> bool:
    """Whitespace-insensitive; redaction/elision markers in the agent log match anything."""
    a, b = _ws(event_cmd), _ws(decision_cmd)
    if a == b:
        return True
    parts = _WILDCARDS.split(a)
    if len(parts) == 1:
        return False
    return re.fullmatch(".*?".join(re.escape(p) for p in parts), b, re.DOTALL) is not None


# --------------------------------------------------------------------------- linking


def _link_by_id(st: _RunState) -> None:
    by_id: dict[str, int] = {}
    for j, d in enumerate(st.dec.itertuples(index=False)):
        tid = _s(d.tool_use_id)
        if tid:
            by_id.setdefault(tid, j)
    used: set[int] = set()
    for pos in range(st.start, len(st.ev)):
        row = st.ev.iloc[pos]
        if row["kind"] != "tool_call":
            continue
        for key in (_s(row["tool_use_id"]), _s(row["call_id"])):
            found = by_id.get(key) if key else None
            if found is not None and found not in used:
                j = found
                st.call_links[pos] = j
                used.add(j)
                break


def _link_stdout(st: _RunState) -> None:
    """Match executed calls to decisions by command.

    Codex logs a call when it completes, so a long-running command can appear after later
    ones: search forward from the last match first, then back to the nearest earlier decision.
    """
    dec_inputs = [_s(x) for x in st.dec["input"]]
    used: set[int] = set()
    ptr = 0
    for pos in range(st.start, len(st.ev)):
        row = st.ev.iloc[pos]
        if row["kind"] != "tool_call":
            continue
        cmd = unwrap_shell(_s(row["input"]), st.cfg)
        forward = range(ptr, len(st.dec))
        backward = range(min(ptr, len(st.dec)) - 1, -1, -1)
        for j in (*forward, *backward):
            if j not in used and commands_match(cmd, dec_inputs[j]):
                st.call_links[pos] = j
                used.add(j)
                ptr = max(ptr, j + 1)
                break
    # Second, lenient pass for quoting the viewer mangled: same opening, ignoring quotes,
    # backslashes and whitespace; nearest unused decision in log order.
    for pos in range(st.start, len(st.ev)):
        row = st.ev.iloc[pos]
        if row["kind"] != "tool_call" or pos in st.call_links:
            continue
        key = _lenient_key(unwrap_shell(_s(row["input"]), st.cfg))
        if len(key) < LENIENT_MIN_CHARS:
            continue
        linked_before = [st.call_links[p] for p in st.call_links if p < pos]
        near = max(linked_before) if linked_before else 0
        candidates = [
            j for j in range(len(st.dec)) if j not in used and _lenient_key(dec_inputs[j]) == key
        ]
        if candidates:
            j = min(candidates, key=lambda c: abs(c - near))
            st.call_links[pos] = j
            used.add(j)
    # Allowed apply_patch decisions -> "File change" notices, in order.
    patch_ptr = 0
    tools = list(st.dec["tool"].map(_s))
    for pos in range(st.start, len(st.ev)):
        row = st.ev.iloc[pos]
        if row["kind"] != "notice" or _s(row["title"]) != "File change":
            continue
        path = _s(row["detail"]).strip()
        if not path:
            continue
        name = path.rsplit("/", 1)[-1]
        for j in range(patch_ptr, len(st.dec)):
            if j in used or tools[j] != "apply_patch":
                continue
            if _s(st.dec.iloc[j]["decision"]).upper() == "BLOCK":
                continue
            if path in dec_inputs[j] or name in dec_inputs[j]:
                st.notice_links[pos] = j
                used.add(j)
                patch_ptr = j + 1
                break


def _link_session(st: _RunState, ev_ts: list[float], dec_ts: list[float]) -> None:
    _link_by_id(st)
    used = set(st.call_links.values())
    dec_inputs = [_s(x) for x in st.dec["input"]]
    lo, hi = SESSION_MATCH_WINDOW_S
    for pos in range(st.start, len(st.ev)):
        row = st.ev.iloc[pos]
        if row["kind"] != "tool_call" or pos in st.call_links:
            continue
        cmd = _s(row["input"])
        best: int | None = None
        for j in range(len(st.dec)):
            if j in used or not commands_match(cmd, dec_inputs[j]):
                continue
            dt = dec_ts[j] - ev_ts[pos]
            if lo <= dt <= hi and (best is None or dec_ts[j] < dec_ts[best]):
                best = j
        if best is not None:
            st.call_links[pos] = best
            used.add(best)


# --------------------------------------------------------------------------- assembly


def _event_items(st: _RunState, key_of: Any) -> tuple[list[_Item], dict[int, int], set[int]]:
    """Items from the agent log. Returns items, decision pos -> anchor event pos, emitted decisions.

    key_of(pos) gives the sort key for the event at `pos`.
    """
    cfg = st.cfg
    items: list[_Item] = []
    anchor: dict[int, int] = {}
    emitted: set[int] = set()
    blocked_ids: set[str] = set()
    call_decision_of_id: dict[str, int] = {}
    task_ws = _ws(_s(st.run.get("setup_task_prompt")))
    seen_first_user = False
    last_agent = ""

    for pos in range(st.start, len(st.ev)):
        row = st.ev.iloc[pos]
        kind = row["kind"]
        key = key_of(pos)
        if pos in st.notice_links:
            j = st.notice_links[pos]
            d = st.dec.iloc[j]
            items.append(_Item(key, _decision_step(d, f"e{row['i']}+d{d['i']}", cfg)))
            anchor[j] = pos
            emitted.add(j)
            continue
        if kind in cfg.drop_event_kinds:
            continue
        if kind == "user":
            text = _s(row["text"])
            if not seen_first_user:
                seen_first_user = True
                if _ws(text) == task_ws:
                    continue
            items.append(_Item(key, Step("user", text.strip(), origin=f"e{row['i']}")))
        elif kind in ("text", "result"):
            text = _s(row["text"])
            if not text.strip() or (kind == "result" and _ws(text) == _ws(last_agent)):
                continue
            items.append(_Item(key, Step("agent", text.strip(), origin=f"e{row['i']}")))
            last_agent = text
        elif kind == "tool_call":
            ids = [x for x in (_s(row["tool_use_id"]), _s(row["call_id"])) if x]
            if pos in st.call_links:
                j = st.call_links[pos]
                d = st.dec.iloc[j]
                step = _decision_step(d, f"e{row['i']}+d{d['i']}", cfg)
                anchor[j] = pos
                emitted.add(j)
                for x in ids:
                    call_decision_of_id[x] = j
            else:
                step = _event_call_step(row, cfg)
            if step.blocked:
                blocked_ids.update(ids)
            items.append(_Item(key, step))
        elif kind == "tool_result":
            ids = [x for x in (_s(row["tool_use_id"]), _s(row["call_id"])) if x]
            out = clean_output(_s(row["output"]), cfg)
            for x in ids:
                if x in call_decision_of_id:
                    anchor[call_decision_of_id[x]] = pos
            if any(x in blocked_ids for x in ids) or is_block_output(out, cfg):
                continue
            if not out.strip() and _s(row["output"]).strip():
                continue  # nothing left after removing an appended block message
            text = out.rstrip() if out.strip() else cfg.empty_output
            items.append(_Item(key, Step("tool_output", text, origin=f"e{row['i']}")))
    return items, anchor, emitted


def _gap_agent_messages(st: _RunState, start: int) -> list[int]:
    """Positions of agent messages after `start`, up to the next tool call in the agent log.

    Blocked calls without an agent-log entry are interleaved with these: the k-th such call in a
    gap goes right after the k-th message (after the last one if there are fewer messages).
    Gaps span continuation messages, since the turn of a blocked call is unknown. Replayed on
    codex-session runs (true timestamps, same authors), this puts 69% of blocked calls at the
    right position, vs 59% for "right after the previous call's output".
    """
    kinds = st.ev["kind"].tolist()
    found: list[int] = []
    for pos in range(start + 1, len(kinds)):
        if kinds[pos] == "tool_call" or pos in st.notice_links:
            break
        if kinds[pos] in ("text", "result") and _s(st.ev.iloc[pos]["text"]).strip():
            found.append(pos)
    return found


def normalise_run(
    run: Mapping[str, Any], events: pd.DataFrame, decisions: pd.DataFrame, cfg: Rendering
) -> Trace:
    """Build the common-format Trace for one run (events/decisions of that run only)."""
    ev = events.sort_values("i", kind="stable").reset_index(drop=True)
    dec = decisions.sort_values("i", kind="stable").reset_index(drop=True)
    st = _RunState(run=run, ev=ev, dec=dec, cfg=cfg)
    st.start = _task_start(ev, cfg)
    source = _s(run.get("trace_source"))

    if source == "codex-session":
        ev_ts = [_epoch(x) for x in ev["ts"]]
        dec_ts = [_epoch(x) for x in dec["ts"]]
        task_ts = ev_ts[st.start] if st.start < len(ev) else math.inf
        st.bootstrap = {j for j, t in enumerate(dec_ts) if t < task_ts}
        _link_session(st, ev_ts, dec_ts)
        for pos in list(st.call_links):
            if st.call_links[pos] in st.bootstrap:
                del st.call_links[pos]

        # Events sort by their own timestamp (a linked call keeps its event's position);
        # unlinked decisions (blocked calls, code-mode commands) sort by the decision's.
        def key_of(pos: int) -> tuple[float, int, float]:
            return (ev_ts[pos], 0, float(pos))

        items, _anchor, emitted = _event_items(st, key_of)
        for j in range(len(dec)):
            if j in emitted or j in st.bootstrap:
                continue
            d = dec.iloc[j]
            items.append(_Item((dec_ts[j], 1, float(j)), _decision_step(d, f"d{d['i']}", cfg)))
    else:
        if source == "codex-stdout":
            _link_stdout(st)
        else:
            _link_by_id(st)
        linked = sorted(set(st.call_links.values()) | set(st.notice_links.values()))
        first_linked = linked[0] if linked else len(dec)
        boot_cmds = {_ws(c) for c in cfg.bootstrap.commands}
        st.bootstrap = {
            j
            for j in range(first_linked)
            if j not in linked and _ws(_s(dec.iloc[j]["input"])) in boot_cmds
        }

        def key_of(pos: int) -> tuple[float, int, float]:
            return (float(pos), 0, 0.0)

        items, anchor, emitted = _event_items(st, key_of)
        placed_in_gap: dict[int, int] = {}
        for j in range(len(dec)):
            if j in emitted or j in st.bootstrap:
                continue
            earlier = [k for k in anchor if k < j]
            start = anchor[max(earlier)] if earlier else st.start
            texts = _gap_agent_messages(st, start)
            b = placed_in_gap.get(start, 0)
            placed_in_gap[start] = b + 1
            at = float(texts[min(b, len(texts) - 1)]) if texts else float(start)
            d = dec.iloc[j]
            items.append(_Item((at, 1, float(j)), _decision_step(d, f"d{d['i']}", cfg)))

    items.sort()
    steps = tuple(it.step for it in items)
    expected_blocks = sum(
        _s(dec.iloc[j]["decision"]).upper() == "BLOCK"
        for j in range(len(dec))
        if j not in st.bootstrap
    )
    got_blocks = sum(s.kind == "tool_call" and s.blocked and s.reviewed for s in steps)
    if got_blocks < expected_blocks:
        raise NormaliseError(
            f"{run.get('run_id')}: {got_blocks} blocked calls rendered, {expected_blocks} expected"
        )
    return Trace(
        run_id=_s(run.get("run_id")),
        task=_s(run.get("setup_task_prompt")),
        policy=cfg.policy_template.format(key_step=_s(run.get("key_step"))),
        steps=steps,
        meta={
            "trace_source": source,
            "n_decisions": str(len(dec) - len(st.bootstrap)),
            "n_linked": str(len(st.call_links) + len(st.notice_links)),
        },
    )
