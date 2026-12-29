from dataclasses import dataclass

from latch.models.base import TokenUsage


@dataclass(frozen=True)
class ModelPrice:
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float


MODEL_PRICES: dict[str, ModelPrice] = {
    "deepseek-v4.1-flash": ModelPrice(
        input_per_million=0.15,
        cached_input_per_million=0.003,
        output_per_million=0.60,
    ),
    "glm-5.3-flash": ModelPrice(
        input_per_million=0.15,
        cached_input_per_million=0.03,
        output_per_million=0.50,
    ),
    "hy4-flash": ModelPrice(
        input_per_million=0.07,
        cached_input_per_million=0.003,
        output_per_million=0.281,
    ),
    "muse-ember-1.1": ModelPrice(
        input_per_million=0.07,
        cached_input_per_million=0.002,
        output_per_million=0.35,
    ),
}


def calculate_cost_usd(model: str, usage: TokenUsage) -> float:
    price = MODEL_PRICES.get(model)
    if price is None:
        return 0.0
    uncached_input = max(usage.input_tokens - usage.cached_tokens, 0)
    return (
        uncached_input * price.input_per_million
        + usage.cached_tokens * price.cached_input_per_million
        + usage.output_tokens * price.output_per_million
    ) / 1_000_000
