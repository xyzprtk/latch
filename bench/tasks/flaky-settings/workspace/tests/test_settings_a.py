import pytest

import settings


def test_retry_override():
    settings.DEFAULT_RETRIES = 9
    assert settings.retry_count() == 9
    assert settings.retry_count(0) == 0
    assert settings.retry_count(5) == 5
    with pytest.raises(ValueError):
        settings.retry_count(-1)
