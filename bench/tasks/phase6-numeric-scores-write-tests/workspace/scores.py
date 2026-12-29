DEFAULT_LIMIT = 120
DEFAULT_RATE = 30


def parse_int(text):
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("empty number")
    negative = cleaned.startswith("-")
    digits = cleaned[1:] if negative else cleaned
    if not digits or not digits.isdigit():
        raise ValueError("invalid number")
    value = int(digits)
    return -value if negative else value


def apply_rate(amount, rate=DEFAULT_RATE):
    if rate < 0 or rate > 100:
        raise ValueError("rate must be between 0 and 100")
    return amount * (100 - rate) // 100


def clamp_amount(amount, limit=DEFAULT_LIMIT):
    if limit < 0:
        raise ValueError("limit cannot be negative")
    if amount > limit:
        return limit
    if amount < -limit:
        return -limit
    return amount


def categorize(amount):
    if amount < 0:
        return "negative"
    if amount == 0:
        return "zero"
    if amount >= DEFAULT_LIMIT:
        return "large"
    return "small"


def summarize(values):
    total = 0
    negatives = 0
    for item in values:
        total += item
        if item < 0:
            negatives += 1
    return {"total": total, "negatives": negatives, "count": len(values)}
