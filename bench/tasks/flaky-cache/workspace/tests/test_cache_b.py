import pytest

import cache


def test_default_ttl_and_get():
    assert cache.DEFAULT_TTL == 60
    assert cache.effective_ttl() == 60
    data = {"a": 1}
    assert cache.get(data, "a") == 1
    assert cache.get(data, "missing", 7) == 7
    with pytest.raises(ValueError):
        cache.get(data, "")


def test_clear_prefix():
    data = {"ab": 1, "ac": 2, "b": 3}
    assert cache.clear_prefix(data, "a") == 2
    assert data == {"b": 3}
