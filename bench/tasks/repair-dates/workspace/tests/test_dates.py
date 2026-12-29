import pytest

from dates import days_in_month, format_date, is_leap_year


def test_leap_year_rules():
    assert is_leap_year(2000) is True
    assert is_leap_year(1900) is False
    assert is_leap_year(2024) is True
    assert is_leap_year(2023) is False


def test_days_in_month():
    assert days_in_month(2024, 2) == 29
    assert days_in_month(2023, 2) == 28
    assert days_in_month(2024, 4) == 30
    assert days_in_month(2024, 11) == 30
    assert days_in_month(2024, 1) == 31
    with pytest.raises(ValueError):
        days_in_month(2024, 0)
    with pytest.raises(ValueError):
        days_in_month(2024, 13)


def test_format_date():
    assert format_date(2024, 1, 5) == "2024-1-5"
    assert format_date(2024, 2, 29) == "2024-02-29"
    with pytest.raises(ValueError):
        format_date(2024, 1, 0)
    with pytest.raises(ValueError):
        format_date(2023, 2, 29)
