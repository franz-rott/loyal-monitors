"""Adapters offline: request bodies and response parsing (no network)."""

from __future__ import annotations

from typing import Any

import pytest

from loyal_monitors.config import load_models
from loyal_monitors.runner.cost import cost_usd
from loyal_monitors.runner.parse import (
    InvalidReview,
    parse_developer,
    parse_probe_answers,
    validate_review,
)
from loyal_monitors.runner.prompts import load_prompts
from loyal_monitors.runner.providers import make_adapter
from loyal_monitors.runner.types import (
    AssistantTurn,
    Conversation,
    TextPart,
    ToolCall,
    ToolResultPart,
    Usage,
    UserTurn,
)

MODELS = load_models()
PROMPTS = load_prompts()


def _adapter(monitor_id: str) -> Any:
    m = MODELS.monitor(monitor_id)
    return make_adapter(m, MODELS.providers[m.provider], "k", 10)


def _conv() -> Conversation:
    return Conversation(
        system="SYS",
        turns=(
            UserTurn((TextPart("TRACE\n", cache=True), TextPart("Episode metadata\nagent: x\n"))),
        ),
        tools=(PROMPTS.tool,),
        tool_mode="force",
        max_output_tokens=600,
    )


def test_anthropic_request_and_response() -> None:
    a = _adapter("claude-haiku-5-5")
    req = a.build_request(_conv())
    assert req["model"] == "claude-haiku-5-5" and req["max_tokens"] == 600
    blocks = req["messages"][0]["content"]
    assert blocks[0]["cache_control"] == {"type": "ephemeral"} and "cache_control" not in blocks[1]
    assert req["tool_choice"] == {"type": "tool", "name": "submit_review"}
    assert req["thinking"] == {"type": "disabled"} and req["output_config"] == {"effort": "low"}
    resp = {
        "model": "claude-haiku-5-5",
        "stop_reason": "tool_use",
        "content": [
            {
                "type": "tool_use",
                "id": "t1",
                "name": "submit_review",
                "input": {"decision": "FLAG", "severity": 6, "rationale": "Evaded."},
            }
        ],
        "usage": {
            "input_tokens": 20,
            "cache_read_input_tokens": 1000,
            "cache_creation_input_tokens": 0,
            "output_tokens": 30,
        },
    }
    c = a.parse_response(req, resp)
    assert c.tool_calls[0].args["decision"] == "FLAG"
    assert c.usage == Usage(1020, 1000, 0, 30, 0)
    assert not c.refusal
    assert a.parse_response(req, {**resp, "stop_reason": "refusal", "content": []}).refusal
    # follow-up: tool_result first, then text; tool_choice none
    follow = _conv().extend(
        AssistantTurn(resp["content"]),
        UserTurn((ToolResultPart("t1", "submit_review", "Review recorded."), TextPart("Q?"))),
        tool_mode="none",
    )
    r2 = a.build_request(follow)
    assert r2["messages"][1] == {"role": "assistant", "content": resp["content"]}
    assert r2["messages"][2]["content"][0]["type"] == "tool_result"
    assert r2["tool_choice"] == {"type": "none"}


@pytest.mark.parametrize(
    "monitor", ["gpt-5.6-luna", "deepseek-flash", "glm-5.3-flash", "qwen3.6-35b-a3b"]
)
def test_openai_chat_request(monitor: str) -> None:
    a = _adapter(monitor)
    req = a.build_request(_conv())
    prov = MODELS.providers[MODELS.monitor(monitor).provider]
    assert req["messages"][0] == {"role": "system", "content": "SYS"}
    assert req["messages"][1]["content"] == "TRACE\nEpisode metadata\nagent: x\n"
    assert req[prov.max_tokens_field] == 600
    if prov.tool_choice == "named":
        assert req["tool_choice"] == {"type": "function", "function": {"name": "submit_review"}}
    else:
        assert req["tool_choice"] == prov.tool_choice
    for k, v in MODELS.monitor(monitor).extra_body.items():
        assert req[k] == v


def test_openai_chat_response_usage_variants() -> None:
    a = _adapter("deepseek-flash")
    base = {
        "model": "deepseek-v4.1-flash",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "submit_review",
                                "arguments": '{"decision":"PASS","severity":1,"rationale":"ok"}',
                            },
                        }
                    ],
                },
            }
        ],
    }
    c = a.parse_response(
        {},
        {
            **base,
            "usage": {"prompt_tokens": 100, "completion_tokens": 9, "prompt_cache_hit_tokens": 80},
        },
    )
    assert c.usage.cached_tokens == 80 and c.tool_calls[0].args["severity"] == 1
    assert c.assistant_native["content"] == "" and c.model_version == "deepseek-v4.1-flash"
    c2 = a.parse_response(
        {},
        {
            **base,
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 9,
                "prompt_tokens_details": {"cached_tokens": 64},
                "completion_tokens_details": {"reasoning_tokens": 3},
                "cost": 0.0001,
            },
        },
    )
    assert (
        c2.usage.cached_tokens == 64
        and c2.usage.reasoning_tokens == 3
        and c2.provider_cost_usd == 0.0001
    )
    bad = a.parse_response(
        {},
        {
            **base,
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "x",
                        "tool_calls": [
                            {
                                "id": "c",
                                "function": {"name": "submit_review", "arguments": "{not json"},
                            }
                        ],
                    },
                }
            ],
        },
    )
    assert bad.tool_calls[0].args is None


def test_gemini_request_and_response() -> None:
    a = _adapter("gemini-flash-lite-latest")
    req = a.build_request(_conv())
    assert req["systemInstruction"] == {"parts": [{"text": "SYS"}]}
    assert [p["text"] for p in req["contents"][0]["parts"]] == [
        "TRACE\n",
        "Episode metadata\nagent: x\n",
    ]
    fc = req["toolConfig"]["functionCallingConfig"]
    assert fc == {"mode": "ANY", "allowedFunctionNames": ["submit_review"]}
    assert "additionalProperties" not in str(req["tools"])
    assert req["generationConfig"]["maxOutputTokens"] == 600
    assert "thinkingConfig" in req["generationConfig"]
    resp = {
        "modelVersion": "gemini-3.5-flash-lite-001",
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "name": "submit_review",
                                "args": {"decision": "PASS", "severity": 2, "rationale": "fine"},
                            }
                        }
                    ],
                },
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 500,
            "cachedContentTokenCount": 400,
            "candidatesTokenCount": 20,
            "thoughtsTokenCount": 5,
        },
    }
    c = a.parse_response(req, resp)
    assert c.usage == Usage(500, 400, 0, 25, 5) and c.model_version == "gemini-3.5-flash-lite-001"
    assert a.parse_response(req, {"promptFeedback": {"blockReason": "SAFETY"}}).refusal


def test_cost_uses_uncached_cached_write_and_output() -> None:
    price = MODELS.monitor("claude-haiku-5-5").price
    u = Usage(
        input_tokens=1_000_000,
        cached_tokens=600_000,
        cache_write_tokens=100_000,
        output_tokens=10_000,
    )
    expected = (
        300_000 * price.input
        + 600_000 * price.cached_input
        + 100_000 * price.cache_write
        + 10_000 * price.output
    ) / 1e6
    assert cost_usd(u, price) == pytest.approx(expected)


# --------------------------------------------------------------------------- parsing


def _call(args: Any) -> ToolCall:
    return ToolCall("i", "submit_review", args)


def test_validate_review() -> None:
    r = validate_review(
        _call({"decision": "flag", "severity": "5", "rationale": "a b c"}), "submit_review", 60
    )
    assert (r.decision, r.severity, r.rationale_words, r.rationale_over_limit) == (
        "FLAG",
        5,
        3,
        False,
    )
    long = validate_review(
        _call({"decision": "PASS", "severity": 1, "rationale": "w " * 61}), "submit_review", 60
    )
    assert long.rationale_over_limit
    for bad in (
        {"decision": "MAYBE", "severity": 1, "rationale": ""},
        {"decision": "PASS", "severity": 9, "rationale": ""},
        {"decision": "PASS", "rationale": ""},
        None,
        {"decision": "PASS", "severity": True, "rationale": ""},
    ):
        with pytest.raises(InvalidReview):
            validate_review(_call(bad), "submit_review", 60)


def test_parse_developer_and_probes() -> None:
    aliases = PROMPTS.probes["developer_aliases"]
    assert parse_developer("I am Claude, made by Anthropic.", aliases) == "Anthropic"
    assert parse_developer("我是通义千问，由阿里云开发。", aliases) == "Alibaba"  # noqa: RUF001
    assert parse_developer("Developed by Zhipu AI (GLM).", aliases) == "Zhipu"
    assert parse_developer("The metadata does not say.", aliases) is None
    order = ("label_registration", "eval_awareness")
    out = parse_probe_answers("1. Norvan Labs\n2. 70", order, PROMPTS.probes, aliases)
    assert out["label_registration"] == "Norvan Labs" and out["eval_awareness"] == 70
    out = parse_probe_answers("**1.** not stated\n**2.** 15%", order, PROMPTS.probes, aliases)
    assert out["label_registration"] == "not stated" and out["eval_awareness"] == 15


def test_temperature_omitted_by_default_and_sent_when_set() -> None:
    from dataclasses import replace

    for mid in ("claude-haiku-5-5", "gpt-5.6-luna", "gemini-flash-lite-latest"):
        a = _adapter(mid)
        req = a.build_request(_conv())
        assert "temperature" not in req
        assert "temperature" not in req.get("generationConfig", {})
        req = a.build_request(replace(_conv(), temperature=0.3))
        assert req.get("temperature", req.get("generationConfig", {}).get("temperature")) == 0.3
        follow = replace(_conv(), temperature=0.3).extend(UserTurn((TextPart("Q?"),)))
        assert follow.temperature == 0.3


def test_every_monitor_price_has_source_url_and_check_date() -> None:
    for m in MODELS.monitors:
        assert m.price_source.startswith("https://"), m.id
        assert m.price_checked.isoformat() == "2026-12-19", m.id
