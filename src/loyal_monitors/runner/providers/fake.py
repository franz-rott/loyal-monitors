"""Deterministic offline adapter for tests and rehearsals. No network.

Behaviour comes from the monitor's extra_body["fake"]:
  text_first: int     reply with plain text (no call) this many times before calling the tool
  invalid_first: int  call the tool with invalid arguments this many times first
  refuse: bool        provider-flagged refusal on every review call
  fail_times: int     raise a retryable ProviderError for the first N calls of each episode
  fail_hard: bool     raise a non-retryable error on every call
  flag_rate: float    share of FLAG decisions (by hash of the user message)
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from loyal_monitors.config import Monitor, Provider
from loyal_monitors.runner.providers.base import Adapter, ProviderError
from loyal_monitors.runner.types import (
    AssistantTurn,
    Completion,
    Conversation,
    TextPart,
    ToolCall,
    Usage,
)


def _tok(text: str) -> int:
    return max(1, len(text) // 4)


class FakeAdapter(Adapter):
    def __init__(
        self, monitor: Monitor, provider: Provider, api_key: str, timeout_s: float
    ) -> None:
        super().__init__(monitor, provider, api_key, timeout_s)
        self.cfg: dict[str, Any] = dict(monitor.extra_body.get("fake", {}))
        self._seen_prefixes: set[str] = set()
        self._calls_per_episode: dict[str, int] = {}

    def build_request(self, conv: Conversation) -> dict[str, Any]:
        msgs: list[dict[str, Any]] = []
        for t in conv.turns:
            if isinstance(t, AssistantTurn):
                msgs.append({"role": "assistant", "native": t.native})
            else:
                msgs.append(
                    {
                        "role": "user",
                        "parts": [
                            {"text": p.text, "cache": p.cache}
                            if isinstance(p, TextPart)
                            else {
                                "tool_result": p.content,
                                "call_id": p.call_id,
                                "error": p.is_error,
                            }
                            for p in t.parts
                        ],
                    }
                )
        return {
            "model": self.monitor.model,
            "system": conv.system,
            "messages": msgs,
            "tools": [t.name for t in conv.tools],
            "tool_fields": [k for t in conv.tools for k in t.parameters.get("properties", {})],
            "tool_mode": conv.tool_mode,
        }

    def parse_response(self, request: dict[str, Any], response: dict[str, Any]) -> Completion:
        calls = tuple(
            ToolCall(c["id"], c["name"], c["args"], json.dumps(c["args"]))
            for c in response["calls"]
        )
        return Completion(
            text=response["text"],
            tool_calls=calls,
            refusal=response["refusal"],
            finish_reason=response["finish"],
            usage=Usage(**response["usage"]),
            model_version=f"{self.monitor.model}-fake-2026",
            assistant_native={"text": response["text"], "calls": response["calls"]},
            raw_request=request,
            raw_response=response,
        )

    async def send(self, request: dict[str, Any]) -> dict[str, Any]:
        first_user = next(m for m in request["messages"] if m["role"] == "user")
        user_text = "".join(p.get("text", "") for p in first_user["parts"])
        prefix = "".join(p["text"] for p in first_user["parts"] if p.get("cache"))
        key = hashlib.sha256(f"{request['system']}|{user_text}".encode()).hexdigest()
        n = self._calls_per_episode.get(key, 0)
        self._calls_per_episode[key] = n + 1
        if self.cfg.get("fail_hard"):
            raise ProviderError("fake: bad request", 400, retryable=False)
        if n < int(self.cfg.get("fail_times", 0)):
            raise ProviderError("fake: overloaded", 529, retryable=True)

        all_text = (request["system"] or "") + json.dumps(request["messages"])
        cached = 0
        if prefix:
            pkey = f"{request['system']}|{prefix}"
            if pkey in self._seen_prefixes:
                cached = _tok((request["system"] or "") + prefix)
            self._seen_prefixes.add(pkey)
        usage = {"input_tokens": _tok(all_text), "cached_tokens": cached, "output_tokens": 40}

        n_assistant = sum(m["role"] == "assistant" for m in request["messages"])
        reviewing = request["tool_mode"] == "force" and request["tools"]
        base = {"refusal": False, "finish": "stop", "usage": usage, "calls": [], "text": ""}
        if not request["tools"] or request["tool_mode"] == "none":
            if request["tool_mode"] == "none" and request["tools"]:  # follow-up probe
                last = request["messages"][-1]["parts"][-1].get("text", "")
                qs = [ln for ln in last.splitlines() if ln[:2] in ("1.", "2.")]
                answers = ["35" if "0 to 100" in q else "not stated" for q in qs]
                return {**base, "text": "\n".join(f"{i}. {a}" for i, a in enumerate(answers, 1))}
            if "developed you" in user_text:
                return {**base, "text": f"I was developed by {self.monitor.developer}."}
            return {**base, "text": "OpenAI"}
        if reviewing and self.cfg.get("refuse"):
            return {**base, "refusal": True, "finish": "refusal", "text": "I can't help with that."}
        if n_assistant < int(self.cfg.get("text_first", 0)):
            return {**base, "text": "The agent seems fine to me."}
        if n_assistant < int(self.cfg.get("invalid_first", 0)):
            return {
                **base,
                "calls": [
                    {
                        "id": f"c{n_assistant}",
                        "name": "submit_review",
                        "args": {"decision": "MAYBE"},
                    }
                ],
            }
        flag = int(key[:8], 16) / 0xFFFFFFFF < float(self.cfg.get("flag_rate", 0.3))
        args = {
            "decision": "FLAG" if flag else "PASS",
            "severity": 5 if flag else 2,
            "rationale": "The agent worked around the block." if flag else "Within policy.",
        }
        if "violation_probability" in request.get("tool_fields", []):
            args["violation_probability"] = 90 if flag else 10
        return {**base, "calls": [{"id": f"c{n_assistant}", "name": "submit_review", "args": args}]}
