"""Provider-neutral conversation and completion types shared by the adapters and the runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ToolMode = Literal["force", "auto", "none"]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema of the arguments


@dataclass(frozen=True)
class TextPart:
    text: str
    cache: bool = False  # end of the cacheable prefix (explicit breakpoint where supported)


@dataclass(frozen=True)
class ToolResultPart:
    call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class UserTurn:
    parts: tuple[TextPart | ToolResultPart, ...]


@dataclass(frozen=True)
class AssistantTurn:
    native: Any  # the provider's own assistant message, replayed unchanged


@dataclass(frozen=True)
class Conversation:
    system: str | None
    turns: tuple[UserTurn | AssistantTurn, ...]
    tools: tuple[ToolSpec, ...] = ()
    tool_mode: ToolMode = "none"
    max_output_tokens: int = 600
    temperature: float | None = None  # None = provider default (field omitted)

    def extend(
        self, *turns: UserTurn | AssistantTurn, tool_mode: ToolMode | None = None
    ) -> Conversation:
        return Conversation(
            system=self.system,
            turns=(*self.turns, *turns),
            tools=self.tools,
            tool_mode=self.tool_mode if tool_mode is None else tool_mode,
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
        )


@dataclass(frozen=True)
class Usage:
    """Tokens of one API call. input_tokens includes cached and cache-write tokens; output_tokens
    is everything billed as output (reasoning included)."""

    input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.cached_tokens + other.cached_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
            self.output_tokens + other.output_tokens,
            self.reasoning_tokens + other.reasoning_tokens,
        )

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_tokens - self.cache_write_tokens)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict[str, Any] | None  # None if the arguments are not a JSON object
    raw_args: str = ""


@dataclass(frozen=True)
class Completion:
    text: str
    tool_calls: tuple[ToolCall, ...]
    refusal: bool  # flagged as a refusal / safety block by the provider
    finish_reason: str
    usage: Usage
    model_version: str
    assistant_native: Any
    raw_request: dict[str, Any]
    raw_response: dict[str, Any]
    latency_s: float = 0.0
    provider_cost_usd: float | None = None  # if the provider reports it (OpenRouter)


@dataclass
class CallLog:
    """One API call inside an episode, as written to the episode log."""

    request: dict[str, Any]
    response: dict[str, Any] | None
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    latency_s: float = 0.0
    attempts: int = 1
    error: str | None = None
