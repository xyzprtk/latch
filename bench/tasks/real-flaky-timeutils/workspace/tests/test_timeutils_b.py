from datetime import timedelta

import timeutils


def test_day_still_means_day():
    assert timeutils.parse_timedelta("1d") == timedelta(days=1)
