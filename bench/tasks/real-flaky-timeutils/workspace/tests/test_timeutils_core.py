from datetime import date, datetime, timedelta, timezone

import pytest

import timeutils


def test_parse_timedelta_units_and_errors():
    assert timeutils.parse_timedelta("1d 2h 3.5m 0s") == timedelta(days=1, seconds=7410)
    assert timeutils.parse_timedelta("2 weeks 1 day") == timedelta(days=15)
    assert timeutils.parse_timedelta("-1.5 weeks 3m 20s") == timedelta(days=-11, seconds=43400)
    assert timeutils.parse_timedelta("") == timedelta(0)
    assert timeutils.parse_timedelta("   ") == timedelta(0)
    with pytest.raises(ValueError):
        timeutils.parse_timedelta("1x")
    with pytest.raises(ValueError):
        timeutils.parse_timedelta("nonsense")


def test_isoparse_formats_and_timezones():
    assert timeutils.isoparse("1970-01-01T00:00:00.851") == datetime(1970, 1, 1, 0, 0, 0, 851000)
    assert timeutils.isoparse("1970-01-01T00:00:00Z") == datetime(1970, 1, 1, tzinfo=timezone.utc)
    assert timeutils.isoparse("1970-01-01T00:00:00+05:30") == datetime(
        1970, 1, 1, tzinfo=timezone(timedelta(hours=5, minutes=30))
    )
    assert timeutils.isoparse("1970-01-01T00:00:00+05:30:15") == datetime(
        1970, 1, 1, tzinfo=timezone(timedelta(hours=5, minutes=30, seconds=15))
    )


def test_daterange_and_timestamp():
    assert list(timeutils.daterange(date(2024, 1, 1), date(2024, 1, 4))) == [
        date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)
    ]
    assert list(timeutils.daterange(date(2024, 1, 1), date(2024, 1, 4), step=2)) == [
        date(2024, 1, 1), date(2024, 1, 3)
    ]
    assert list(timeutils.daterange(date(2024, 1, 1), date(2024, 1, 4), inclusive=True))[-1] == date(2024, 1, 4)
    assert timeutils.dt_to_timestamp(datetime(1970, 1, 1, tzinfo=timezone.utc)) == 0.0
    assert timeutils.dt_to_timestamp(datetime(1970, 1, 1)) == 0.0
    assert timeutils.dt_to_timestamp(datetime(1970, 1, 1, 0, 0, 1, tzinfo=timezone.utc)) == 1.0
