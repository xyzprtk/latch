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
    snapshot = Settings().snapshot()
    assert snapshot["model"] == "deepseek-v4.1-flash"
    assert "api_key" not in snapshot
    assert "secret" not in str(snapshot).lower()
