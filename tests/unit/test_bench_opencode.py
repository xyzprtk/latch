import json
from pathlib import Path

from latch_bench.opencode_harness import OpenCodeEnvironment, _is_usage_limit_error


def test_usage_limit_error_detection() -> None:
    assert _is_usage_limit_error("provider.rate_limit 429 Too Many Requests")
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
