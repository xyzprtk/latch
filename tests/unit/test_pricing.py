import pytest

from latch.models.base import TokenUsage
from latch.models.pricing import calculate_cost_usd


def test_cost_matches_provider_list_cost_examples() -> None:
    deepseek = calculate_cost_usd(
        "deepseek-v4.1-flash", TokenUsage(input_tokens=36, output_tokens=20)
    )
    glm = calculate_cost_usd("glm-5.3-flash", TokenUsage(input_tokens=18, output_tokens=9))
    assert deepseek == pytest.approx(1.74e-05)
    assert glm == pytest.approx(7.2e-06)


def test_cached_tokens_use_cache_price() -> None:
    cost = calculate_cost_usd(
        "deepseek-v4.1-flash",
        TokenUsage(input_tokens=100, cached_tokens=40, output_tokens=10),
    )
    assert cost == pytest.approx((60 * 0.15 + 40 * 0.003 + 10 * 0.60) / 1_000_000)


def test_unknown_model_costs_zero() -> None:
    assert calculate_cost_usd("unknown", TokenUsage(input_tokens=10, output_tokens=10)) == 0.0


def test_deepseek_peak_multiplier_matches_go_list_pricing() -> None:
    from datetime import UTC, datetime

    usage = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    base = calculate_cost_usd("deepseek-v4.1-flash", usage)
    weekday_peak = datetime(2026, 12, 29, 2, 0, tzinfo=UTC)
    weekday_off_peak = datetime(2026, 12, 29, 5, 0, tzinfo=UTC)
    weekend_peak = datetime(2026, 12, 27, 2, 0, tzinfo=UTC)
    assert calculate_cost_usd("deepseek-v4.1-flash", usage, at=weekday_peak) == pytest.approx(
        base * 2
    )
    assert calculate_cost_usd(
        "deepseek-v4.1-flash", usage, at=weekday_off_peak
    ) == pytest.approx(base)
    assert calculate_cost_usd("deepseek-v4.1-flash", usage, at=weekend_peak) == pytest.approx(
        base
    )
    assert calculate_cost_usd("glm-5.3-flash", usage, at=weekday_peak) == pytest.approx(
        calculate_cost_usd("glm-5.3-flash", usage)
    )
