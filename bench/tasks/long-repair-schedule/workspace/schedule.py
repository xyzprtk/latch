from dataclasses import dataclass


@dataclass(frozen=True)
class Slot:
    day: str
    start: int
    end: int
    title: str


def parse_time(text: str) -> int:
    cleaned = text.strip()
    parts = cleaned.split(":")
    if len(parts) != 2:
        raise ValueError("time must be HH:MM")
    hour_text, minute_text = parts
    if not hour_text.isdigit() or not minute_text.isdigit():
        raise ValueError("time must be digits")
    if len(minute_text) != 2 or len(hour_text) not in (1, 2):
        raise ValueError("time must be HH:MM")
    hour = int(hour_text)
    minute = int(minute_text)
    if hour > 23 or minute > 59:
        raise ValueError("time out of range")
    return hour * 60 + minute


def format_time(minutes: int) -> str:
    if minutes < 0 or minutes >= 24 * 60:
        raise ValueError("minutes out of range")
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def parse_slot(line: str) -> Slot:
    fields = [field.strip() for field in line.split(",")]
    if len(fields) != 3:
        raise ValueError("expected day, range, title")
    day, range_text, title = fields
    if not day or not title:
        raise ValueError("day and title are required")
    if "-" not in range_text:
        raise ValueError("range must be HH:MM-HH:MM")
    start_text, end_text = range_text.split("-", 1)
    start = parse_time(start_text)
    end = parse_time(end_text)
    if end <= start:
        raise ValueError("end must be after start")
    return Slot(day=day, start=start, end=end, title=title)


def duration(slot: Slot) -> int:
    return slot.end - slot.start


def overlaps(first: Slot, second: Slot) -> bool:
    if first.day != second.day:
        return False
    return first.start < second.end and second.start < first.end


def find_conflicts(slots: list[Slot]) -> list[tuple[int, int]]:
    conflicts = []
    for left in range(len(slots)):
        for right in range(left + 1, len(slots)):
            if overlaps(slots[left], slots[right]):
                conflicts.append((left, right))
    return conflicts


def add_slot(slots: list[Slot], new: Slot) -> list[Slot]:
    for existing in slots:
        if overlaps(existing, new):
            raise ValueError(f"conflicts with {existing.title}")
    combined = [*slots, new]
    combined.sort(key=lambda item: (item.day, item.start))
    return combined


def busy_minutes(slots: list[Slot]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for slot in slots:
        totals[slot.day] = totals.get(slot.day, 0) + duration(slot)
    return dict(sorted(totals.items()))


def busiest_day(slots: list[Slot]) -> str | None:
    totals = busy_minutes(slots)
    if not totals:
        return None
    highest = max(totals.values())
    return sorted(day for day, minutes in totals.items() if minutes == highest)[0]


def free_windows(
    slots: list[Slot], day: str, day_start: int = 9 * 60, day_end: int = 17 * 60
) -> list[tuple[int, int]]:
    if day_end <= day_start:
        raise ValueError("day_end must be after day_start")
    intervals = sorted((slot.start, slot.end) for slot in slots if slot.day == day)
    windows: list[tuple[int, int]] = []
    cursor = day_start
    for start, end in intervals:
        if end <= day_start or start >= day_end:
            continue
        if start > cursor:
            windows.append((cursor, min(start, day_end)))
        cursor = max(cursor, end)
    if cursor < day_end:
        windows.append((cursor, day_end))
    return [(start, end) for start, end in windows if start < end]
