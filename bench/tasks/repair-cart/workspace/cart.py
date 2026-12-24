def subtotal(prices):
    total = 0
    for price in prices:
        if price < 0:
            raise ValueError("price cannot be negative")
        total += price
    return total


def discount(total, percent):
    if percent < 0 or percent > 100:
        raise ValueError("percent must be between 0 and 100")
    return round(total * (100 - percent) / 100, 2)


def shipping(total):
    if total >= 100:
        return 0
    if total >= 50:
        return 5
    return 10
