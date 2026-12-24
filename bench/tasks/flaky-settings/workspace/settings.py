DEFAULT_RETRIES = 3


def retry_count(override=None):
    if override is None:
        return DEFAULT_RETRIES
    if override < 0:
        raise ValueError("retries cannot be negative")
    return override


def with_retries(options, override=None):
    result = dict(options)
    result["retries"] = retry_count(override)
    return result


def merge_config(base, override=None):
    if not override:
        return dict(base)
    merged = dict(base)
    merged.update(override)
    return merged
