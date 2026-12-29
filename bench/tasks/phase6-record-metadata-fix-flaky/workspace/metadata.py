DEFAULT_PREFIX = "met_"


def parse_pair(text):
    if "=" not in text:
        raise ValueError("missing equals")
    key, value = text.split("=", 1)
    key = key.strip()
    value = value.strip()
    if not key:
        raise ValueError("empty key")
    if not value:
        raise ValueError("empty value")
    return key, value


def parse_tags(text):
    tags = set()
    for part in text.split(","):
        tag = part.strip().lower()
        if tag:
            tags.add(tag)
    return tags


def merge_tags(base, extra):
    return sorted(base | extra)


def format_tags(tags, upper=False):
    ordered = sorted(tags, key=lambda item: item.lower())
    if upper:
        ordered = [item.upper() for item in ordered]
    return ",".join(ordered)


def filter_tags(tags, prefix=DEFAULT_PREFIX):
    if not prefix:
        return set(tags)
    return {tag for tag in tags if tag.startswith(prefix)}
