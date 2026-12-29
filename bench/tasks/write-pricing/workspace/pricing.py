def apply_tax(amount, rate):
    if amount < 0:
        raise ValueError("amount cannot be negative")
    if rate < 0:
        raise ValueError("rate cannot be negative")
    return round(amount * (1 + rate), 2)


def bulk_price(quantity, unit_price):
    if quantity <= 0:
        raise ValueError("quantity must be positive")
    if quantity >= 100:
        factor = 0.8
    elif quantity >= 50:
        factor = 0.9
    else:
        factor = 1.0
    return round(quantity * unit_price * factor, 2)


def clamp_discount(percent):
    if percent < 0:
        return 0
    if percent > 50:
        return 50
    return percent
