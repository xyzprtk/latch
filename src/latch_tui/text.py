import re

_ESCAPE_SEQUENCE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)?|[@-Z\\-_])"
)
_CONTROL = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f-\x9f\u200e\u200f\u202a-\u202e\u2066-\u2069]"
)


def clean_text(text: str) -> str:
    text = _ESCAPE_SEQUENCE.sub("", text.replace("\r\n", "\n"))
    return _CONTROL.sub("", text).expandtabs(4)


def reveal_controls(text: str) -> str:
    return _CONTROL.sub(
        lambda match: match.group().encode("unicode_escape").decode("ascii"), text
    ).expandtabs(4)


def split_unfinished_escape(text: str) -> tuple[str, str]:
    start = text.rfind("\x1b", -64)
    if start < 0 or _ESCAPE_SEQUENCE.match(text, start):
        return text, ""
    return text[:start], text[start:]


def first_line(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}m {rest:02d}s"
