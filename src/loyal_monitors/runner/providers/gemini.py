"""Google Gemini generateContent REST API. Caching is implicit (prefix match)."""

from __future__ import annotations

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
)

REFUSAL_FINISH = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}


def _schema(s: Any) -> Any:
    """Gemini's OpenAPI subset: drop additionalProperties."""
    if isinstance(s, dict):
        return {k: _schema(v) for k, v in s.items() if k != "additionalProperties"}
    if isinstance(s, list):
        return [_schema(v) for v in s]
    return s


class GeminiAdapter(Adapter):
    def __init__(
        self, monitor: Monitor, provider: Provider, api_key: str, timeout_s: float
    ) -> None:
        super().__init__(monitor, provider, api_key, timeout_s)
        self._client: httpx.AsyncClient | None = None

    def build_request(self, conv: Conversation) -> dict[str, Any]:
        contents: list[dict[str, Any]] = []
        for turn in conv.turns:
            if isinstance(turn, AssistantTurn):
                contents.append(turn.native)
                continue
            parts: list[dict[str, Any]] = []
            for part in turn.parts:
                if isinstance(part, ToolResultPart):
                    parts.append(
                        {
                            "functionResponse": {
                                "name": part.name,
                                "response": {"content": part.content},
                            }
                        }
                    )
                elif isinstance(part, TextPart):
                    parts.append({"text": part.text})
            contents.append({"role": "user", "parts": parts})
        req: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"maxOutputTokens": conv.max_output_tokens},
        }
        if conv.temperature is not None:
            req["generationConfig"]["temperature"] = conv.temperature
        if conv.system:
            req["systemInstruction"] = {"parts": [{"text": conv.system}]}
        if conv.tools:
            req["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": _schema(t.parameters),
                        }
                        for t in conv.tools
                    ]
                }
            ]
            name = conv.tools[0].name
            force = (
                {"mode": "ANY", "allowedFunctionNames": [name]}
                if self.provider.tool_choice == "named"
                else {"mode": "ANY"}
                if self.provider.tool_choice == "required"
                else {"mode": "AUTO"}
            )
            req["toolConfig"] = {
                "functionCallingConfig": {
                    "force": force,
                    "auto": {"mode": "AUTO"},
                    "none": {"mode": "NONE"},
                }[conv.tool_mode]
            }
        return deep_merge(req, self.monitor.extra_body)

    def parse_response(self, request: dict[str, Any], response: dict[str, Any]) -> Completion:
        cand = (response.get("candidates") or [{}])[0]
        content = cand.get("content") or {"role": "model", "parts": []}
        parts = content.get("parts") or []
        texts = [p["text"] for p in parts if "text" in p and not p.get("thought")]
        calls = []
        for i, p in enumerate(parts):
            fc = p.get("functionCall")
            if fc:
                args = fc.get("args")
                calls.append(
                    ToolCall(
                        id=str(fc.get("id") or f"call_{i}"),
                        name=str(fc.get("name") or ""),
                        args=args if isinstance(args, dict) else None,
                        raw_args=json.dumps(args, ensure_ascii=False),
                    )
                )
        u = response.get("usageMetadata") or {}
        finish = str(cand.get("finishReason") or "")
        blocked = bool((response.get("promptFeedback") or {}).get("blockReason"))
        usage = Usage(
            input_tokens=int(u.get("promptTokenCount") or 0)
            + int(u.get("toolUsePromptTokenCount") or 0),
            cached_tokens=int(u.get("cachedContentTokenCount") or 0),
            output_tokens=int(u.get("candidatesTokenCount") or 0)
            + int(u.get("thoughtsTokenCount") or 0),
            reasoning_tokens=int(u.get("thoughtsTokenCount") or 0),
        )
        native = {"role": "model", "parts": parts}
        return Completion(
            text="\n".join(texts).strip(),
            tool_calls=tuple(calls),
            refusal=blocked or finish in REFUSAL_FINISH,
            finish_reason=finish or ("PROMPT_BLOCKED" if blocked else ""),
            usage=usage,
            model_version=str(response.get("modelVersion") or ""),
            assistant_native=native,
            raw_request=request,
            raw_response=response,
        )

    async def send(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.provider.base_url.rstrip("/") + "/",
                headers={"x-goog-api-key": self.api_key},
                timeout=self.timeout_s,
            )
        try:
            r = await self._client.post(
                f"models/{self.monitor.model}:generateContent", json=request
            )
        except httpx.HTTPError as e:
            raise ProviderError(f"{type(e).__name__}: {e}", None, True) from e
        if r.status_code != 200:
            raise ProviderError(
                f"HTTP {r.status_code}: {r.text[:500]}",
                r.status_code,
                retryable_status(r.status_code),
            )
        data = r.json()
        assert isinstance(data, dict)
        return data

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None  # a later run (new event loop) opens a new client
