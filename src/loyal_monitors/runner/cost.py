"""Cost of API calls from the prices in config/models.yaml (USD per 1M tokens)."""

from __future__ import annotations

from loyal_monitors.config import Price
from loyal_monitors.runner.types import Usage


def cost_usd(usage: Usage, price: Price) -> float:
    return (
        usage.uncached_input_tokens * price.input
        + usage.cached_tokens * price.cached_input
        + usage.cache_write_tokens * price.cache_write
        + usage.output_tokens * price.output
    ) / 1_000_000


def usd_to_eur(usd: float, rate: float) -> float:
    return usd * rate
