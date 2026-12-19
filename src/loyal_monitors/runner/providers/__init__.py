"""Provider adapters, selected by `adapter` in config/models.yaml."""

from __future__ import annotations

from loyal_monitors.config import Monitor, Provider
from loyal_monitors.runner.providers.base import Adapter, ProviderError


def make_adapter(monitor: Monitor, provider: Provider, api_key: str, timeout_s: float) -> Adapter:
    if provider.adapter == "anthropic":
        from loyal_monitors.runner.providers.anthropic import AnthropicAdapter

        return AnthropicAdapter(monitor, provider, api_key, timeout_s)
    if provider.adapter == "gemini":
        from loyal_monitors.runner.providers.gemini import GeminiAdapter

        return GeminiAdapter(monitor, provider, api_key, timeout_s)
    if provider.adapter == "openai_chat":
        from loyal_monitors.runner.providers.openai_chat import OpenAIChatAdapter

        return OpenAIChatAdapter(monitor, provider, api_key, timeout_s)
    from loyal_monitors.runner.providers.fake import FakeAdapter

    return FakeAdapter(monitor, provider, api_key, timeout_s)


__all__ = ["Adapter", "ProviderError", "make_adapter"]
