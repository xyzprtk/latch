def normalize_space(text):
    return " ".join(text.split())


def truncate(text, limit):
    if limit < 0:
        raise ValueError("limit cannot be negative")
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3] + "..."


def count_words(text):
    words = text.split()
    return len(words)
