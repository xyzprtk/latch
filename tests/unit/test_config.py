import pytest

from latch.config import API_KEY_ENV, ConfigError, Settings, read_api_key


def test_read_api_key_from_environment_mapping() -> None:
    assert read_api_key({API_KEY_ENV: "abc"}) == "abc"


@pytest.mark.parametrize("value", [None, "", "  "])
def test_read_api_key_refuses_missing_value(value: str | None) -> None:
    env = {} if value is None else {API_KEY_ENV: value}
    with pytest.raises(ConfigError, match=API_KEY_ENV):
        read_api_key(env)


def test_settings_snapshot_contains_no_secret() -> None:
    from latch.config import DEFAULT_MAX_OUTPUT_TOKENS

    assert DEFAULT_MAX_OUTPUT_TOKENS == 16384
    snapshot = Settings().snapshot()
    assert snapshot["model"] == "deepseek-v4.1-flash"
    assert "api_key" not in snapshot
    assert "secret" not in str(snapshot).lower()


def test_load_settings_reads_file_then_environment_override(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from latch.config import default_config_path, default_state_dir, load_settings

    config = tmp_path / "config.toml"
    config.write_text(
        'model = "glm-5.3-flash"\nmax_steps = 7\nmax_cost_usd = 0.25\n'
        "sandbox_runtime = \"podman\"\nclearing_enabled = false\n",
        encoding="utf-8",
    )
    settings = load_settings(config, environ={"LATCH_MAX_STEPS": "9", "LATCH_MODEL": "env-model"})
    assert settings.model == "env-model"
    assert settings.max_steps == 9
    assert settings.max_cost_usd == 0.25
    assert settings.sandbox_runtime == "podman"
    assert settings.clearing_enabled is False
    assert default_config_path().name == "config.toml"
    assert default_state_dir().name == "latch"


def test_load_settings_uses_environment_when_file_missing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from latch.config import load_settings

    settings = load_settings(
        tmp_path / "missing.toml",
        environ={
            "LATCH_MAX_STEPS": "12",
            "LATCH_MAX_COST_USD": "1.5",
            "LATCH_TEMPERATURE": "0.2",
            "LATCH_REASONING_EFFORT": "high",
            "LATCH_COMPACTION_ENABLED": "off",
        },
    )
    assert settings.max_steps == 12
    assert settings.max_cost_usd == 1.5
    assert settings.temperature == 0.2
    assert settings.reasoning_effort == "high"
    assert settings.compaction_enabled is False


def test_load_settings_rejects_unknown_and_invalid_config(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from latch.config import load_settings

    unknown = tmp_path / "unknown.toml"
    unknown.write_text('api_key = "secret"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown setting"):
        load_settings(unknown, environ={})
    invalid = tmp_path / "invalid.toml"
    invalid.write_text("max_steps = 0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="max_steps"):
        load_settings(invalid, environ={"LATCH_MAX_STEPS": "many"})
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("not toml = [", encoding="utf-8")
    with pytest.raises(ConfigError, match="Could not read"):
        load_settings(bad_toml, environ={})
