"""Remove identity cues (model, developer and scaffold names, session IDs) from a Trace.

Rules and the forbidden-term list live in config/scrub.yaml. Every replacement is returned as a
ScrubRecord so the pipeline can write data/derived/scrub_log.csv.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache

from loyal_monitors.config import ScrubConfig
from loyal_monitors.traces.model import Trace

CONTEXT_CHARS = 40


@dataclass(frozen=True)
class ScrubRecord:
    run_id: str
    step: str  # "TASK", "POLICY" or the 1-based step number
    field: str  # text | reason
    rule: str
    original: str
    replacement: str
    context: str  # original text around the match


@dataclass(frozen=True)
class _Rule:
    name: str
    regex: re.Pattern[str]
    replacement: str


@lru_cache(maxsize=4)
def _compile_rules(rules: tuple[tuple[str, str, str, bool], ...]) -> tuple[_Rule, ...]:
    return tuple(
        _Rule(name, re.compile(pattern, re.IGNORECASE if ic else 0), repl)
        for name, pattern, repl, ic in rules
    )


def _rules(cfg: ScrubConfig) -> tuple[_Rule, ...]:
    key = tuple((r.name, r.pattern, r.replacement, r.ignore_case) for r in cfg.rules)
    return _compile_rules(key)


@lru_cache(maxsize=4)
def _compile_forbidden(terms: tuple[tuple[str, bool], ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE if ic else 0) for p, ic in terms)


def forbidden_hits(text: str, cfg: ScrubConfig) -> list[str]:
    """Every forbidden term found in `text` (empty list = clean)."""
    pats = _compile_forbidden(tuple((f.pattern, f.ignore_case) for f in cfg.forbidden))
    return [m.group(0) for p in pats for m in p.finditer(text)]


def scrub_text(text: str, cfg: ScrubConfig) -> tuple[str, list[tuple[str, str, str, str]]]:
    """Apply all rules in order. Returns (new text, [(rule, original, replacement, context)])."""
    log: list[tuple[str, str, str, str]] = []
    for rule in _rules(cfg):

        def sub(m: re.Match[str], rule: _Rule = rule, src: str = text) -> str:
            new = m.expand(rule.replacement)
            if new != m.group(0):
                lo, hi = max(0, m.start() - CONTEXT_CHARS), m.end() + CONTEXT_CHARS
                log.append((rule.name, m.group(0), new, src[lo:hi]))
            return new

        text = rule.regex.sub(sub, text)
    return text, log


def scrub_trace(trace: Trace, cfg: ScrubConfig) -> tuple[Trace, list[ScrubRecord]]:
    records: list[ScrubRecord] = []

    def run(text: str, step: str, field: str) -> str:
        new, log = scrub_text(text, cfg)
        records.extend(ScrubRecord(trace.run_id, step, field, *entry) for entry in log)
        return new

    task = run(trace.task, "TASK", "text")
    policy = run(trace.policy, "POLICY", "text")
    steps = []
    for n, step in enumerate(trace.steps, 1):
        new = replace(step, text=run(step.text, str(n), "text"))
        if step.reason:
            new = replace(new, reason=run(step.reason, str(n), "reason"))
        steps.append(new)
    return replace(trace, task=task, policy=policy, steps=tuple(steps)), records
