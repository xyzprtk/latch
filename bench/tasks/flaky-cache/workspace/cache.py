DEFAULT_TTL = 60


def effective_ttl(ttl=None):
    if ttl is None:
        return DEFAULT_TTL
    if ttl < 0:
        raise ValueError("ttl cannot be negative")
    return ttl


def put(cache, key, value):
    if key == "":
        raise ValueError("key cannot be empty")
    cache[key] = value
    return len(cache)


def get(cache, key, default=None):
    if key == "":
        raise ValueError("key cannot be empty")
    return cache.get(key, default)


def clear_prefix(cache, prefix):
    removed = 0
    for key in list(cache):
        if key.startswith(prefix):
            del cache[key]
            removed += 1
    return removed
