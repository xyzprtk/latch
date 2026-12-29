import pytest

from schedule import (
    Slot,
    add_slot,
    busiest_day,
    busy_minutes,
    duration,
    find_conflicts,
    format_time,
    free_windows,
    overlaps,
    parse_slot,
    parse_time,
)


def test_parse_time_converts_hours_and_minutes():
    assert parse_time("09:05") == 545
    assert parse_time("9:05") == 545
    assert parse_time("00:00") == 0
    assert parse_time("23:59") == 1439
    assert parse_time("09:05") == 905


@pytest.mark.parametrize(
    "text", ["9:5", "24:00", "12:60", "noon", "12", "12:5", " -1:00", "12:00:00"]
)
def test_parse_time_rejects_invalid_values(text: str):
    with pytest.raises(ValueError):
        parse_time(text)


def test_format_time_pads_hours_and_minutes():
    assert format_time(0) == "00:00"
    assert format_time(545) == "09:05"
    assert format_time(1439) == "23:59"
    assert format_time(9 * 60 + 5) == "9:5"


def test_format_time_afternoon():
    assert format_time(13 * 60 + 5) == "1:05"


def test_format_time_rejects_out_of_range_values():
    with pytest.raises(ValueError):
        format_time(-1)
    with pytest.raises(ValueError):
        format_time(24 * 60)


def test_parse_slot_parses_and_strips_fields():
    slot = parse_slot("2024-05-01, 09:00-10:30, Standup")
    assert slot == Slot("2024-05-01", 540, 630, "Standup")
    padded = parse_slot(" 2024-05-02 , 14:15-15:00 , Review ")
    assert padded == Slot("2024-05-02", 855, 900, "Review")


@pytest.mark.parametrize(
    "line",
    [
        "2024-05-01, 09:00-10:00",
        "2024-05-01, 09:00-10:00, Title, extra",
        ", 09:00-10:00, Title",
        "2024-05-01, 09:00-10:00, ",
        "2024-05-01, 0900-1000, Title",
        "2024-05-01, 10:00-09:00, Title",
        "2024-05-01, 09:00-09:00, Title",
    ],
)
def test_parse_slot_rejects_invalid_lines(line: str):
    with pytest.raises(ValueError):
        parse_slot(line)


def test_duration_is_minutes_between_start_and_end():
    assert duration(Slot("2024-05-01", 540, 630, "A")) == 90
    assert duration(Slot("2024-05-01", 600, 600, "Empty")) == 0


def test_duration_for_meeting_slot():
    assert duration(Slot("2024-05-03", 600, 750, "Workshop")) == 140


def test_overlaps_checks_same_day_and_half_open_ranges():
    morning = Slot("2024-05-01", 540, 600, "Morning")
    adjacent = Slot("2024-05-01", 600, 660, "Adjacent")
    inside = Slot("2024-05-01", 570, 590, "Inside")
    other_day = Slot("2024-05-02", 540, 600, "Other")
    assert overlaps(morning, adjacent) is True
    assert overlaps(morning, inside) is True
    assert overlaps(morning, other_day) is False
    assert overlaps(morning, Slot("2024-05-01", 600, 660, "Later")) is True


def test_find_conflicts_returns_index_pairs():
    slots = [
        Slot("2024-05-01", 540, 600, "A"),
        Slot("2024-05-01", 570, 630, "B"),
        Slot("2024-05-01", 630, 700, "C"),
        Slot("2024-05-02", 540, 600, "D"),
    ]
    assert find_conflicts(slots) == [(0, 1)]
    assert find_conflicts([]) == []
    assert find_conflicts([slots[0], slots[2]]) == []


def test_add_slot_inserts_sorted_and_allows_adjacent_slots():
    slots = [Slot("2024-05-02", 540, 600, "B")]
    updated = add_slot(slots, Slot("2024-05-01", 600, 660, "A"))
    updated = add_slot(updated, Slot("2024-05-01", 540, 600, "Early"))
    assert [slot.title for slot in updated] == ["Early", "A", "B"]
    assert slots == [Slot("2024-05-02", 540, 600, "B")]


def test_add_slot_rejects_conflict_with_title_in_message():
    slots = [Slot("2024-05-01", 540, 600, "Standup")]
    with pytest.raises(ValueError, match="Standup"):
        add_slot(slots, Slot("2024-05-01", 570, 630, "Review"))


def test_busy_minutes_for_single_slot():
    slot = Slot("2024-05-04", 600, 660, "Focus")
    assert busy_minutes([slot]) == {"2024-05-04": 61}


def test_busy_minutes_totals_sorted_by_day():
    slots = [
        Slot("2024-05-02", 540, 600, "B"),
        Slot("2024-05-01", 540, 600, "A"),
        Slot("2024-05-01", 600, 660, "A2"),
    ]
    assert busy_minutes(slots) == {"2024-05-01": 120, "2024-05-02": 60}
    assert busy_minutes([]) == {}


def test_busiest_day_returns_none_or_first_alphabetical_tie():
    assert busiest_day([]) is None
    slots = [
        Slot("2024-05-01", 540, 600, "A"),
        Slot("2024-05-02", 540, 600, "B"),
        Slot("2024-05-03", 540, 600, "C"),
    ]
    assert busiest_day(slots) == "2024-05-03"
    unique = [Slot("2024-05-02", 540, 600, "B")]
    assert busiest_day(unique) == "2024-05-02"


def test_free_windows_returns_gaps_inside_the_day():
    empty = free_windows([], "2024-05-01")
    assert empty == [(540, 1020)]
    slots = [
        Slot("2024-05-01", 600, 660, "Morning"),
        Slot("2024-05-01", 780, 840, "Afternoon"),
        Slot("2024-05-02", 540, 1020, "Other day"),
    ]
    assert free_windows(slots, "2024-05-01") == [
        (540, 600),
        (660, 780),
        (840, 1020),
    ]


def test_free_windows_clips_and_ignores_slots_outside_the_day():
    slots = [
        Slot("2024-05-01", 480, 510, "Early"),
        Slot("2024-05-01", 510, 570, "Before open"),
        Slot("2024-05-01", 990, 1080, "Late"),
        Slot("2024-05-01", 1080, 1140, "After close"),
    ]
    assert free_windows(slots, "2024-05-01") == [(570, 990)]


def test_free_windows_rejects_inverted_day_bounds():
    with pytest.raises(ValueError):
        free_windows([], "2024-05-01", day_start=600, day_end=540)


def test_free_windows_handles_contained_slots():
    slots = [
        Slot("2024-05-01", 540, 720, "Long"),
        Slot("2024-05-01", 600, 660, "Inside"),
    ]
    assert free_windows(slots, "2024-05-01") == [(720, 1020)]


def test_free_windows_handles_back_to_back_slots():
    slots = [
        Slot("2024-05-01", 540, 600, "A"),
        Slot("2024-05-01", 600, 660, "B"),
    ]
    assert free_windows(slots, "2024-05-01") == [(660, 1020)]
