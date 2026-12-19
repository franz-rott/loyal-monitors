"""Common adapter interface. Each adapter turns a neutral Conversation into one API request and
the response into a Completion; build_request/parse_response are pure (tested offline)."""

from __future__ import annotations

import abc
import copy
import time
from typing import Any

from loyal_monitors.config import Monitor, Provider
from loyal_monitors.runner.types import Completion, Conversation


class ProviderError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, retryable: bool = True) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable


def retryable_status(status: int) -> bool:
    return status in (408, 409, 425, 429) or status >= 500


def deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Adapter(abc.ABC):
    def __init__(
        self, monitor: Monitor, provider: Provider, api_key: str, timeout_s: float
    ) -> None:
        self.monitor = monitor
        self.provider = provider
        self.api_key = api_key
        self.timeout_s = timeout_s

    @abc.abstractmethod
    def build_request(self, conv: Conversation) -> dict[str, Any]: ...

    @abc.abstractmethod
    def parse_response(self, request: dict[str, Any], response: dict[str, Any]) -> Completion: ...

    @abc.abstractmethod
    async def send(self, request: dict[str, Any]) -> dict[str, Any]:
        """POST the request; return the JSON response. Raises ProviderError."""

    async def complete(self, conv: Conversation) -> Completion:
        request = self.build_request(conv)
        t0 = time.perf_counter()
        response = await self.send(request)
        c = self.parse_response(request, response)
        return Completion(**{**c.__dict__, "latency_s": time.perf_counter() - t0})

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        pass
