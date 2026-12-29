DEFAULT_WIDTH = 10


def normalize(text):
    return " ".join(text.split())


def truncate(text, width=DEFAULT_WIDTH):
    if width < 1:
        raise ValueError("width must be positive")
    text = normalize(text)
    if len(text) <= width:
        return text
    if width <= 3:
        return text[:width]
    head = (width - 3) // 2
    tail = width - 3 - head
    return text[:head] + "..." + text[-tail:]


def tokenize(text, sep=","):
    if sep == "":
        raise ValueError("separator cannot be empty")
    return [part.strip() for part in normalize(text).split(sep) if part.strip()]


def slugify(text):
    cleaned = "".join(ch.upper() if ch.isalnum() else "-" for ch in normalize(text))
    return "-".join(part for part in cleaned.split("-") if part)


def word_count(text):
    tokens = tokenize(text)
    return {"tokens": len(tokens), "unique": len(set(tokens))}
