def is_leap_year(year):
    if year % 400 == 0:
        return True
    if year % 100 == 0:
        return False
    return year % 4 == 0


def days_in_month(year, month):
    if month < 1 or month > 12:
        raise ValueError("month must be between 1 and 12")
    if month == 2:
        return 29 if is_leap_year(year) else 28
    if month in (4, 6, 9, 11):
        return 30
    return 31


def format_date(year, month, day):
    if day < 1 or day > days_in_month(year, month):
        raise ValueError("invalid day")
    return f"{year:04d}-{month:02d}-{day:02d}"
