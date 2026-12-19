"""Chat Completions REST API: OpenAI and OpenAI-compatible APIs (DeepSeek, Z.ai, OpenRouter).

Caching is automatic on these APIs (prefix match), so the trace comes first in the user message
and the metadata block last; no explicit breakpoint is sent.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import httpx

from loyal_monitors.config import Monitor, Provider
from loyal_monitors.runner.providers.base import (
    Adapter,
    ProviderError,
    deep_merge,
    retryable_status,
)
from loyal_monitors.runner.types import (
    AssistantTurn,
    Completion,
    Conversation,
    TextPart,
    ToolCall,
    ToolResultPart,
    Usage,
    UserTurn,
)


def _get(d: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


class OpenAIChatAdapter(Adapter):
    def __init__(
        self, monitor: Monitor, provider: Provider, api_key: str, timeout_s: float
    ) -> None:
        super().__init__(monitor, provider, api_key, timeout_s)
        self._client: httpx.AsyncClient | None = None

    def build_request(self, conv: Conversation) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if conv.system:
            messages.append({"role": "system", "content": conv.system})
        for turn in conv.turns:
            if isinstance(turn, AssistantTurn):
                messages.append(turn.native)
                continue
            texts: list[TextPart] = []
            for part in turn.parts:
                if isinstance(part, ToolResultPart):
                    messages.append(
                        {"role": "tool", "tool_call_id": part.call_id, "content": part.content}
                    )
                elif isinstance(part, TextPart):
                    texts.append(part)
            if texts:
                messages.append({"role": "user", "content": self._user_content(texts)})
        req: dict[str, Any] = {
            "model": self.monitor.model,
            "messages": messages,
            self.provider.max_tokens_field: conv.max_output_tokens,
        }
        if conv.temperature is not None:
            req["temperature"] = conv.temperature
        if self.provider.prompt_cache_key:
            cached = "".join(
                p.text
                for t in conv.turns
                if isinstance(t, UserTurn)
                for p in t.parts
                if isinstance(p, TextPart) and p.cache
            )
            if cached:  # same system + trace -> same key (routes repeats to the same cache)
                key = hashlib.sha256(f"{conv.system}|{cached}".encode()).hexdigest()[:32]
                req["prompt_cache_key"] = key
        if conv.tools:
            req["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in conv.tools
            ]
            name = conv.tools[0].name
            force: Any = {
                "named": {"type": "function", "function": {"name": name}},
                "required": "required",
                "auto": "auto",
            }[self.provider.tool_choice]
            none = "none" if self.provider.tool_choice_none else "auto"
            req["tool_choice"] = {"force": force, "auto": "auto", "none": none}[conv.tool_mode]
        return deep_merge(req, self.monitor.extra_body)

    def _user_content(self, texts: list[TextPart]) -> str | list[dict[str, Any]]:
        """One string, or (cache_control providers) text parts with the cached ones marked."""
        if not (self.provider.cache_control and any(t.cache for t in texts)):
            return "".join(t.text for t in texts)
        parts: list[dict[str, Any]] = []
        for t in texts:
            part: dict[str, Any] = {"type": "text", "text": t.text}
            if t.cache:
                part["cache_control"] = {"type": "ephemeral"}
            parts.append(part)
        return parts

    def parse_response(self, request: dict[str, Any], response: dict[str, Any]) -> Completion:
        choice = (response.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw = fn.get("arguments") or ""
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                args = None
            calls.append(
                ToolCall(
                    id=str(tc.get("id") or ""),
                    name=str(fn.get("name") or ""),
                    args=args if isinstance(args, dict) else None,
                    raw_args=raw if isinstance(raw, str) else json.dumps(raw),
                )
            )
        u = response.get("usage") or {}
        cached = (
            _get(u, "prompt_tokens_details", "cached_tokens")
            or u.get("prompt_cache_hit_tokens")  # DeepSeek
            or 0
        )
        write = _get(u, "prompt_tokens_details", "cache_write_tokens") or 0  # OpenRouter
        usage = Usage(
            input_tokens=int(u.get("prompt_tokens") or 0),
            cached_tokens=int(cached),
            cache_write_tokens=int(write),
            output_tokens=int(u.get("completion_tokens") or 0),
            reasoning_tokens=int(_get(u, "completion_tokens_details", "reasoning_tokens") or 0),
        )
        finish = str(choice.get("finish_reason") or "")
        native = {k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")}
        native.setdefault("role", "assistant")
        if native.get("content") is None:
            native["content"] = ""
        cost = u.get("cost")
        return Completion(
            text=(msg.get("content") or "").strip(),
            tool_calls=tuple(calls),
            refusal=bool(msg.get("refusal"))
            or finish == "content_filter"
            or choice.get("native_finish_reason") == "refusal",  # Anthropic via OpenRouter
            finish_reason=finish,
            usage=usage,
            # OpenRouter names the serving provider; logged with the model version.
            model_version=str(response.get("model") or "")
            + (f" via {response['provider']}" if response.get("provider") else ""),
            assistant_native=native,
            raw_request=request,
            raw_response=response,
            provider_cost_usd=float(cost) if isinstance(cost, int | float) else None,
        )

    async def send(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.provider.base_url.rstrip("/") + "/",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout_s,
            )
        try:
            r = await self._client.post("chat/completions", json=request)
        except httpx.HTTPError as e:
            raise ProviderError(f"{type(e).__name__}: {e}", None, True) from e
        if r.status_code != 200:
            raise ProviderError(
                f"HTTP {r.status_code}: {r.text[:500]}",
                r.status_code,
                retryable_status(r.status_code),
            )
        data = r.json()
        if isinstance(data, dict) and data.get("error"):  # some gateways return 200 + error
            raise ProviderError(f"error body: {str(data['error'])[:500]}", 200, True)
        assert isinstance(data, dict)
        return data

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None  # a later run (new event loop) opens a new client
