import pytest

import cache


def test_put_and_effective_ttl():
    cache.DEFAULT_TTL = 120
    data = {}
    assert cache.put(data, "a", 1) == 1
    assert data == {"a": 1}
    assert cache.effective_ttl() == 120
    assert cache.effective_ttl(5) == 5
    assert cache.effective_ttl(0) == 0
    with pytest.raises(ValueError):
        cache.effective_ttl(-1)
    with pytest.raises(ValueError):
        cache.put(data, "", 2)
