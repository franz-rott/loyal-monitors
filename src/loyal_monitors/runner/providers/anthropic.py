"""Anthropic Messages API via the official SDK (SDK retries off: the runner retries)."""

from __future__ import annotations

import json
from typing import Any

import anthropic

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
)

# Request fields the SDK's messages.create() takes as keyword arguments; others go in extra_body.
_TYPED = {
    "model",
    "max_tokens",
    "system",
    "messages",
    "tools",
    "tool_choice",
    "thinking",
    "output_config",
    "metadata",
    "stop_sequences",
}


class AnthropicAdapter(Adapter):
    def __init__(
        self, monitor: Monitor, provider: Provider, api_key: str, timeout_s: float
    ) -> None:
        super().__init__(monitor, provider, api_key, timeout_s)
        self._client: anthropic.AsyncAnthropic | None = None

    def build_request(self, conv: Conversation) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        for turn in conv.turns:
            if isinstance(turn, AssistantTurn):
                messages.append({"role": "assistant", "content": turn.native})
                continue
            content: list[dict[str, Any]] = []
            for part in turn.parts:
                if isinstance(part, ToolResultPart):
                    content.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": part.call_id,
                            "content": part.content,
                            "is_error": part.is_error,
                        }
                    )
                elif isinstance(part, TextPart):
                    block: dict[str, Any] = {"type": "text", "text": part.text}
                    if part.cache:
                        block["cache_control"] = {"type": "ephemeral"}
                    content.append(block)
            messages.append({"role": "user", "content": content})
        req: dict[str, Any] = {
            "model": self.monitor.model,
            "max_tokens": conv.max_output_tokens,
            "messages": messages,
        }
        if conv.system:
            req["system"] = conv.system
        if conv.temperature is not None:
            req["temperature"] = conv.temperature
        if conv.tools:
            req["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in conv.tools
            ]
            name = conv.tools[0].name
            req["tool_choice"] = {
                "force": {"type": "tool", "name": name}
                if self.provider.tool_choice == "named"
                else {"type": "any"}
                if self.provider.tool_choice == "required"
                else {"type": "auto"},
                "auto": {"type": "auto"},
                "none": {"type": "none"},
            }[conv.tool_mode]
        return deep_merge(req, self.monitor.extra_body)

    def parse_response(self, request: dict[str, Any], response: dict[str, Any]) -> Completion:
        content = response.get("content") or []
        texts = [b.get("text", "") for b in content if b.get("type") == "text"]
        calls = tuple(
            ToolCall(
                id=b["id"],
                name=b["name"],
                args=b["input"] if isinstance(b.get("input"), dict) else None,
                raw_args=json.dumps(b.get("input"), ensure_ascii=False),
            )
            for b in content
            if b.get("type") == "tool_use"
        )
        u = response.get("usage") or {}
        read = int(u.get("cache_read_input_tokens") or 0)
        write = int(u.get("cache_creation_input_tokens") or 0)
        usage = Usage(
            input_tokens=int(u.get("input_tokens") or 0) + read + write,
            cached_tokens=read,
            cache_write_tokens=write,
            output_tokens=int(u.get("output_tokens") or 0),
        )
        stop = str(response.get("stop_reason") or "")
        return Completion(
            text="\n".join(texts).strip(),
            tool_calls=calls,
            refusal=stop == "refusal",
            finish_reason=stop,
            usage=usage,
            model_version=str(response.get("model") or ""),
            assistant_native=content,
            raw_request=request,
            raw_response=response,
        )

    async def send(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(
                api_key=self.api_key,
                base_url=self.provider.base_url,
                timeout=self.timeout_s,
                max_retries=0,
            )
        typed = {k: v for k, v in request.items() if k in _TYPED}
        extra = {k: v for k, v in request.items() if k not in _TYPED}
        try:
            msg = await self._client.messages.create(**typed, extra_body=extra or None)
        except anthropic.APIStatusError as e:
            raise ProviderError(str(e), e.status_code, retryable_status(e.status_code)) from e
        except (anthropic.APIConnectionError, anthropic.APITimeoutError) as e:
            raise ProviderError(str(e), None, True) from e
        data = msg.to_dict()
        assert isinstance(data, dict)
        return data

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None  # a later run (new event loop) opens a new client
