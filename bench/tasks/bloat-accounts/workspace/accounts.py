class InsufficientFunds(ValueError):
    pass


def deposit(balance, amount):
    if amount <= 0:
        raise ValueError("amount must be positive")
    return balance + amount


def withdraw(balance, amount):
    if amount <= 0:
        raise ValueError("amount must be positive")
    if amount > balance:
        raise InsufficientFunds("insufficient funds")
    return balance - amount


def apply_interest(balance, rate):
    if rate < 0:
        raise ValueError("rate cannot be negative")
    if balance >= 1000:
        return round(balance * (1 + rate + 0.01), 2)
    return round(balance * (1 + rate), 2)
