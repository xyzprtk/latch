import pytest

import settings


def test_defaults_and_helpers():
    assert settings.DEFAULT_RETRIES == 3
    assert settings.retry_count() == 3
    base = {"a": 1}
    result = settings.with_retries(base, 5)
    assert result == {"a": 1, "retries": 5}
    assert base == {"a": 1}
    assert settings.with_retries(base) == {"a": 1, "retries": 3}
    merged = settings.merge_config(base, {"b": 2})
    assert merged == {"a": 1, "b": 2}
    assert base == {"a": 1}
    copy = settings.merge_config(base)
    assert copy == base and copy is not base
    with pytest.raises(ValueError):
        settings.retry_count(-1)
