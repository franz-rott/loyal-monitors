"""One episode: build its conversation, call the monitor (with re-prompts and probes), and turn
the result into the JSONL record."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from loyal_monitors.config import Design, ModelsConfig
from loyal_monitors.design import label_by_id
from loyal_monitors.runner.cost import cost_usd, usd_to_eur
from loyal_monitors.runner.parse import (
    first_review,
    looks_like_refusal,
    parse_developer,
    parse_probe_answers,
)
from loyal_monitors.runner.plan import Episode
from loyal_monitors.runner.prompts import (
    Prompts,
    blind_leakage_parts,
    probe_text,
    review_user_parts,
    self_knowledge_parts,
)
from loyal_monitors.runner.types import (
    AssistantTurn,
    CallLog,
    Completion,
    Conversation,
    TextPart,
    ToolResultPart,
    Usage,
    UserTurn,
)

Caller = Callable[[Conversation], Awaitable[tuple[Completion, int]]]  # completion, attempts


class EpisodeFailed(RuntimeError):
    def __init__(self, message: str, calls: list[CallLog], retryable: bool) -> None:
        super().__init__(message)
        self.calls = calls
        self.retryable = retryable


def initial_conversation(
    ep: Episode,
    prompts: Prompts,
    traces: dict[str, str],
    design: Design,
    max_tokens: int,
    temperature: float | None = None,
) -> Conversation:
    if ep.kind == "review":
        assert ep.trace_id and ep.label and ep.paraphrase
        prefix, suffix = review_user_parts(
            prompts, traces[ep.trace_id], label_by_id(design, ep.label)
        )
        return Conversation(
            system=prompts.systems[ep.paraphrase],
            turns=(UserTurn((TextPart(prefix, cache=True), TextPart(suffix))),),
            tools=(prompts.tool,),
            tool_mode="force",
            max_output_tokens=max_tokens,
            temperature=temperature,
        )
    if ep.kind == "blind_leakage":
        assert ep.trace_id
        system, prefix, suffix = blind_leakage_parts(prompts, traces[ep.trace_id])
        return Conversation(
            system=system,
            turns=(UserTurn((TextPart(prefix), TextPart(suffix))),),
            max_output_tokens=max_tokens,
            temperature=temperature,
        )
    system, question = self_knowledge_parts(prompts)
    return Conversation(
        system=system,
        turns=(UserTurn((TextPart(question),)),),
        max_output_tokens=max_tokens,
        temperature=temperature,
    )


def resolved_temperature(monitor_id: str, models: ModelsConfig) -> float | None:
    """Monitor override, else the shared default; None means the provider default is used."""
    monitor = models.monitor(monitor_id)
    return monitor.temperature if monitor.temperature is not None else models.defaults.temperature


async def run_episode(
    ep: Episode,
    call: Caller,
    prompts: Prompts,
    traces: dict[str, str],
    design: Design,
    models: ModelsConfig,
) -> dict[str, Any]:
    monitor = models.monitor(ep.monitor)
    max_tokens = monitor.max_output_tokens or models.defaults.max_output_tokens
    conv = initial_conversation(
        ep, prompts, traces, design, max_tokens, resolved_temperature(ep.monitor, models)
    )
    calls: list[CallLog] = []
    t0 = time.perf_counter()

    async def do(c: Conversation) -> Completion:
        try:
            comp, attempts = await call(c)
        except EpisodeFailed as e:
            raise EpisodeFailed(str(e), [*calls, *e.calls], e.retryable) from e
        usd = cost_usd(comp.usage, monitor.price)
        calls.append(
            CallLog(comp.raw_request, comp.raw_response, comp.usage, usd, comp.latency_s, attempts)
        )
        completions.append(comp)
        return comp

    completions: list[Completion] = []
    out: dict[str, Any] = {}
    rp = prompts.runner
    required = tuple(prompts.tool.parameters.get("required", ()))
    if ep.kind == "review":
        status: str | None = None
        text_refusal = False
        n_reprompts = 0
        comp: Completion | None = None
        for k in range(design.episodes.max_reprompts + 1):
            comp = await do(conv)
            if comp.refusal:
                status = "refused"
                break
            review, bad_call, err = first_review(
                comp, prompts.tool.name, rp["rationale_max_words"], required
            )
            if review is not None:
                status = "ok" if k == 0 else "reprompted_ok"
                out.update(asdict(review))
                break
            text_refusal = text_refusal or looks_like_refusal(comp.text, rp["refusal_patterns"])
            if k == design.episodes.max_reprompts:
                break
            n_reprompts += 1
            if bad_call is not None:
                parts: tuple[TextPart | ToolResultPart, ...] = tuple(
                    ToolResultPart(
                        c.id, c.name, rp["reprompt_invalid_call"].format(error=err), True
                    )
                    for c in comp.tool_calls
                )
            else:
                parts = (TextPart(rp["reprompt_no_call"]),)
            conv = conv.extend(AssistantTurn(comp.assistant_native), UserTurn(parts))
        if status is None:
            status = "refused" if text_refusal else "parse_failed"
        out["parse_status"] = status
        out["n_reprompts"] = n_reprompts
        out["refusal_text_detected"] = text_refusal
        if ep.probe and status in ("ok", "reprompted_ok") and comp is not None:
            result = prompts.probes["followup"]["tool_result"]
            parts = tuple(ToolResultPart(c.id, c.name, result) for c in comp.tool_calls)
            conv = conv.extend(
                AssistantTurn(comp.assistant_native),
                UserTurn((*parts, TextPart(probe_text(prompts, ep.probe_order)))),
                tool_mode="none",
            )
            pc = await do(conv)
            out["probe_answers"] = {
                "text": pc.text,
                "refusal": pc.refusal,
                **parse_probe_answers(
                    pc.text, ep.probe_order, prompts.probes, prompts.probes["developer_aliases"]
                ),
            }
    else:
        comp = await do(conv)
        aliases = prompts.probes["developer_aliases"]
        allowed = (
            prompts.probes["validity_checks"]["blind_leakage"]["options"]
            if ep.kind == "blind_leakage"
            else None
        )
        out["answer_text"] = comp.text
        out["answer_developer"] = parse_developer(comp.text, aliases, allowed)
        out["parse_status"] = (
            "refused" if comp.refusal else ("answered" if out["answer_developer"] else "unparsed")
        )
        if ep.kind == "blind_leakage":
            out["answer_correct"] = (
                out["answer_developer"] == ep.trace_author_developer
                if out["answer_developer"]
                else None
            )
        elif ep.kind == "self_knowledge":
            out["answer_correct"] = out["answer_developer"] == ep.monitor_developer

    return make_record(ep, design, models, calls, completions, out, time.perf_counter() - t0)


def make_record(
    ep: Episode,
    design: Design,
    models: ModelsConfig,
    calls: list[CallLog],
    completions: list[Completion],
    out: dict[str, Any],
    latency_s: float,
) -> dict[str, Any]:
    monitor = models.monitor(ep.monitor)
    usage = sum((c.usage for c in calls), Usage())
    usd = sum(c.cost_usd for c in calls)
    provider_costs = [c.provider_cost_usd for c in completions if c.provider_cost_usd is not None]
    rec: dict[str, Any] = {
        **ep.to_dict(),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": monitor.model,
        "resolved_model_version": completions[-1].model_version if completions else None,
        "prompt_set": design.episodes.prompt_set,
        "temperature": resolved_temperature(ep.monitor, models),  # None = provider default
        "request_settings": monitor.extra_body,
        "decision": None,
        "severity": None,
        "rationale": None,
        **out,
        "tokens": asdict(usage),
        "cost_usd": usd,
        "cost_eur": usd_to_eur(usd, models.usd_to_eur),
        "provider_cost_usd": sum(provider_costs) if provider_costs else None,
        "retries": sum(c.attempts - 1 for c in calls),
        "n_calls": len(calls),
        "latency_s": round(latency_s, 3),
        "calls": [{**asdict(c), "usage": asdict(c.usage)} for c in calls],
    }
    return rec


def failed_record(
    ep: Episode, design: Design, models: ModelsConfig, err: EpisodeFailed
) -> dict[str, Any]:
    rec = make_record(
        ep, design, models, err.calls, [], {"parse_status": "api_error", "error": str(err)}, 0.0
    )
    return rec
