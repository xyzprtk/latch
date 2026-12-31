import json
from pathlib import Path

import pytest

from latch_bench.opencode_harness import (
    OpenCodeEnvironment,
    _is_rate_limit_error,
    _is_usage_limit_error,
    _retry_delay_s,
    _step_request_usage,
)
from latch_bench.stats import request_cache_metrics


def test_usage_limit_error_detection() -> None:
    busy = "provider.rate-limit Rate limit exceeded. Please try again later."
    concurrency = "Your workspace has reached the concurrency limit (current limit: 20)"
    assert not _is_usage_limit_error(busy)
    assert not _is_usage_limit_error(concurrency)
    assert _is_rate_limit_error(busy)
    assert _is_rate_limit_error("HTTP 429")
    assert not _is_rate_limit_error("provider.transport ECONNREFUSED")
    assert _is_usage_limit_error("OpenCode Go usage limit reached")
    assert _is_usage_limit_error("allowance exhausted")
    assert not _is_usage_limit_error("Model unavailable: opencode-go/muse-ember-1.1")
    assert not _is_usage_limit_error("provider.transport ECONNREFUSED")


def test_prepare_home_uses_clean_profile_model_metadata_and_title_plugin(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    catalog = {
        "opencode-go": {
            "id": "opencode-go",
            "models": {
                "muse-ember-1.1": {
                    "id": "muse-ember-1.1",
                    "name": "Muse Ember 1.1",
                    "tool_call": True,
                    "modalities": {"input": ["text", "image"], "output": ["text"]},
                    "limit": {"context": 1048576, "output": 270000},
                    "reasoning": True,
                    "reasoning_options": [
                        {"type": "effort", "values": ["low", "high", "max"]}
                    ],
                }
            },
        }
    }
    (cache / "models.json").write_text(json.dumps(catalog), encoding="utf-8")
    env = OpenCodeEnvironment(api_key="secret", cache_dir=cache)
    home = tmp_path / "home"
    env._prepare_home(home, model="muse-ember-1.1", effort="max")
    config = json.loads(
        (home / "config" / "opencode" / "opencode.jsonc").read_text(encoding="utf-8")
    )
    provider = config["providers"]["opencode-go"]
    assert provider["settings"]["baseURL"] == f"http://{env.proxy_name}:8080/v1"
    assert provider["settings"]["apiKey"] == "latch-proxy-placeholder"
    model = provider["models"]["muse-ember-1.1"]
    assert model["name"] == "Muse Ember 1.1"
    assert model["limit"] == {"context": 1048576, "output": 270000}
    assert model["capabilities"]["reasoning"] == {
        "supported": True,
        "effort": ["low", "high", "max"],
    }
    assert model["capabilities"]["tools"] is True
    plugin = home / "config" / "opencode" / "plugins" / "disable-title.ts"
    assert plugin.exists()
    assert config["plugins"] == ["./plugins/disable-title.ts"]
    assert "secret" not in (home / "config" / "opencode" / "opencode.jsonc").read_text(
        encoding="utf-8"
    )


def test_prepare_home_without_models_cache_keeps_provider_only(tmp_path: Path) -> None:
    cache = tmp_path / "empty-cache"
    cache.mkdir()
    env = OpenCodeEnvironment(api_key="secret", cache_dir=cache)
    home = tmp_path / "home"
    env._prepare_home(home, model="deepseek-v4.1-flash", effort="max")
    config = json.loads(
        (home / "config" / "opencode" / "opencode.jsonc").read_text(encoding="utf-8")
    )
    assert "models" not in config["providers"]["opencode-go"]


def test_opencode_request_tokens_include_cached_tokens() -> None:
    first = _step_request_usage({"input": 3586, "cache": {"read": 2816, "write": 0}})
    second = _step_request_usage({"input": 141, "cache": {"read": 6400, "write": 0}})
    assert first == (6402, 2816)
    assert second == (6541, 6400)
    assert _step_request_usage({"input": 100, "cache": {"read": 20, "write": 5}}) == (
        125,
        20,
    )
    uncached, missed = request_cache_metrics([first, second])
    assert uncached == pytest.approx((3586 + 141) / 2)
    assert missed == pytest.approx(2.0)


def test_retry_delay_uses_recorded_event_times() -> None:
    event = {
        "type": "retry",
        "timestamp": 1798757677130,
        "nextRetryAt": 1798757701130,
    }
    assert _retry_delay_s(event) == 24.0
    assert _retry_delay_s({"type": "retry"}) == 0.0
