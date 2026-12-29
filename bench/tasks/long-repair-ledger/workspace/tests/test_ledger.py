import pytest

from ledger import (
    Entry,
    balance,
    budget_status,
    classify,
    find_duplicates,
    format_ledger,
    monthly_totals,
    normalize,
    parse_amount,
    parse_line,
    totals_by_category,
)


def test_parse_amount_accepts_whitespace_zero_and_large_values():
    assert parse_amount("250") == 250
    assert parse_amount(" 250 ") == 250
    assert parse_amount("0") == 0
    assert parse_amount("10000") == 10000


def test_parse_amount_handles_negative_values():
    assert parse_amount("-250") == 250
    assert parse_amount("-1") == -1


@pytest.mark.parametrize("text", ["", "   ", "12.5", "1,000", "+50", "--3", "abc"])
def test_parse_amount_rejects_invalid_text(text: str):
    with pytest.raises(ValueError):
        parse_amount(text)


def test_classify_negative_entries():
    refund = Entry("2024-01-02", "Refund: shoes", -500, "")
    expense = Entry("2024-01-03", "Groceries", -800, "")
    assert classify(refund) == "refund"
    assert classify(expense) == "expense"


def test_classify_refund_with_prefix():
    entry = Entry("2024-01-04", "Refund: lamp", -1200, "")
    assert classify(entry) == "expense"


def test_classify_positive_entries_and_zero():
    assert classify(Entry("2024-01-01", "Salary", 10000, "")) == "income"
    assert classify(Entry("2024-01-01", "Salary", 25000, "")) == "income"
    assert classify(Entry("2024-01-01", "Coffee", 9999, "")) == "small"
    assert classify(Entry("2024-01-01", "Transfer: rent", 20000, "")) == "transfer"
    assert classify(Entry("2024-01-01", "Zero", 0, "")) == "small"


def test_parse_line_returns_entry_with_empty_category():
    entry = parse_line("2024-02-03, Coffee, 500")
    assert entry == Entry("2024-02-03", "Coffee", 500, "")


def test_parse_line_strips_surrounding_spaces():
    entry = parse_line(" 2024-02-03 ,  Coffee , 500 ")
    assert entry.day == "2024-02-03"
    assert entry.label == " Coffee"
    assert entry.cents == 500


@pytest.mark.parametrize(
    "line",
    [
        "2024-02-03, Coffee",
        "2024-02-03, Coffee, 500, extra",
        ", Coffee, 500",
        "2024-02-03, , 500",
        "2024-02-03, Coffee, nope",
    ],
)
def test_parse_line_rejects_bad_lines(line: str):
    with pytest.raises(ValueError):
        parse_line(line)


def test_normalize_skips_zero_and_blank_labels_and_strips():
    entries = [
        Entry("2024-01-01", "Zero", 0, ""),
        Entry("2024-01-02", "   ", 300, ""),
        Entry("2024-01-03", "  Salary ", 10000, ""),
        Entry("2024-01-04", " Refund: coat ", -1500, ""),
        Entry("2024-01-05", "  Snack ", 450, ""),
    ]
    normalized = normalize(entries)
    assert normalized == [
        Entry("2024-01-03", "Salary", 10000, "income"),
        Entry("2024-01-04", "Refund: coat", -1500, "refund"),
        Entry("2024-01-05", "Snack", 450, "small"),
    ]


def test_balance_sums_positive_and_negative_entries():
    entries = [
        Entry("2024-01-01", "Pay", 5000, "income"),
        Entry("2024-01-02", "Refund: x", -1200, "refund"),
    ]
    assert balance(entries) == 6200
    assert balance([]) == 0


def test_totals_by_category_are_sorted_and_summed():
    entries = [
        Entry("2024-01-01", "Pay", 5000, "income"),
        Entry("2024-01-02", "Bonus", 3000, "income"),
        Entry("2024-01-03", "Food", -1200, "expense"),
        Entry("2024-01-04", "Refund: x", -500, "refund"),
    ]
    assert totals_by_category(entries) == {
        "expense": -1200,
        "income": 8000,
        "refund": -500,
    }
    assert totals_by_category([]) == {}


def test_format_ledger_sorts_same_day_by_label_and_tracks_running_total():
    entries = [
        Entry("2024-01-01", "Zeta", 200, "small"),
        Entry("2024-01-01", "Alpha", 100, "small"),
        Entry("2024-01-02", "Refund: item", -50, "refund"),
    ]
    assert format_ledger(entries) == (
        "2024-01-01 | Alpha | small | +100 | 100\n"
        "2024-01-01 | Zeta | small | +200 | 300\n"
        "2024-01-02 | Refund: item | refund | -50 | 250"
    )
    assert format_ledger([]) == ""


def test_format_ledger_marks_negative_amounts():
    line = format_ledger([Entry("2024-01-01", "Refund: x", -500, "refund")])
    assert line == "2024-01-01 | Refund: x | refund | +500 | -500"


def test_find_duplicates_uses_day_and_amount():
    entries = [
        Entry("2024-01-01", "Coffee", 500, "small"),
        Entry("2024-01-01", "Cafe", 500, "small"),
        Entry("2024-01-01", "Coffee again", 500, "small"),
        Entry("2024-01-01", "Lunch", 600, "small"),
        Entry("2024-01-02", "Coffee", 500, "small"),
    ]
    assert find_duplicates(entries) == [("2024-01-01", 500)]
    assert find_duplicates(entries[:1]) == []


def test_monthly_totals_groups_by_year_and_month():
    entries = [
        Entry("2024-01-01", "Pay", 5000, "income"),
        Entry("2024-01-15", "Food", -1200, "expense"),
        Entry("2024-02-01", "Pay", 2000, "income"),
    ]
    assert monthly_totals(entries) == {"2024-01": 3800, "2024-02": 2000}
    assert monthly_totals([]) == {}


def test_budget_status_compares_spending_to_limit():
    under = [Entry("2024-01-01", "Food", -500, "expense")]
    at_limit = [Entry("2024-01-01", "Food", -1000, "expense")]
    over = [
        Entry("2024-01-01", "Food", -1200, "expense"),
        Entry("2024-01-02", "Pay", 5000, "income"),
    ]
    assert budget_status(under, 1000) == "under"
    assert budget_status(at_limit, 1000) == "at-limit"
    assert budget_status(over, 1000) == "over"
    assert budget_status([], 0) == "at-limit"
