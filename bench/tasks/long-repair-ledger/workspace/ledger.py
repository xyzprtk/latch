from dataclasses import dataclass


@dataclass(frozen=True)
class Entry:
    day: str
    label: str
    cents: int
    category: str


def parse_amount(text: str) -> int:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("empty amount")
    negative = cleaned.startswith("-")
    digits = cleaned[1:] if negative else cleaned
    if not digits or not digits.isdigit():
        raise ValueError(f"invalid amount: {text!r}")
    value = int(digits)
    return -value if negative else value


def classify(entry: Entry) -> str:
    label = entry.label.lower()
    if entry.cents < 0:
        return "refund" if label.startswith("refund") else "expense"
    if label.startswith("transfer"):
        return "transfer"
    if entry.cents >= 10000:
        return "income"
    return "small"


def parse_line(line: str) -> Entry:
    fields = [field.strip() for field in line.split(",")]
    if len(fields) != 3:
        raise ValueError("expected three fields")
    day, label, amount = fields
    if not day or not label:
        raise ValueError("day and label are required")
    return Entry(day=day, label=label, cents=parse_amount(amount), category="")


def normalize(entries: list[Entry]) -> list[Entry]:
    result = []
    for entry in entries:
        label = entry.label.strip()
        if entry.cents == 0 or not label:
            continue
        base = Entry(day=entry.day, label=label, cents=entry.cents, category="")
        result.append(
            Entry(
                day=base.day,
                label=base.label,
                cents=base.cents,
                category=classify(base),
            )
        )
    return result


def balance(entries: list[Entry]) -> int:
    return sum(entry.cents for entry in entries)


def totals_by_category(entries: list[Entry]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for entry in entries:
        totals[entry.category] = totals.get(entry.category, 0) + entry.cents
    return dict(sorted(totals.items()))


def format_ledger(entries: list[Entry]) -> str:
    lines = []
    running = 0
    for entry in sorted(entries, key=lambda item: (item.day, item.label)):
        running += entry.cents
        sign = "-" if entry.cents < 0 else "+"
        lines.append(
            f"{entry.day} | {entry.label} | {entry.category} | "
            f"{sign}{abs(entry.cents)} | {running}"
        )
    return "\n".join(lines)


def find_duplicates(entries: list[Entry]) -> list[tuple[str, int]]:
    seen: set[tuple[str, int]] = set()
    duplicates: list[tuple[str, int]] = []
    for entry in entries:
        key = (entry.day, entry.cents)
        if key in seen and key not in duplicates:
            duplicates.append(key)
        seen.add(key)
    return duplicates


def monthly_totals(entries: list[Entry]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for entry in entries:
        month = entry.day[:7]
        totals[month] = totals.get(month, 0) + entry.cents
    return dict(sorted(totals.items()))


def budget_status(entries: list[Entry], limit_cents: int) -> str:
    spent = sum(-entry.cents for entry in entries if entry.cents < 0)
    if spent > limit_cents:
        return "over"
    if spent == limit_cents:
        return "at-limit"
    return "under"
