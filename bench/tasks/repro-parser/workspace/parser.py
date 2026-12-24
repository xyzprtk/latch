def parse_pair(text):
    if "=" not in text:
        raise ValueError("missing '='")
    key, value = text.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError("empty key")
    return key, value


def parse_flags(text):
    flags = set()
    for part in text.split(","):
        part = part.strip()
        if part:
            flags.add(part.lower())
    return flags


def join_flags(flags):
    return ",".join(sorted(flag.upper() for flag in flags))
