import json
import os
import re
import stat
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

HIDDEN = "[hidden by Latch]"
MIN_LENGTH = 8
MAX_FILE_BYTES = 1_000_000

KNOWN_FORMATS = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"
    r"(?:[\s\S]{0,10000}?-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----|[\sA-Za-z0-9+/=\\]*)"
    r"|(?<![\w-])(?:"
    r"(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|gh[pousr]_[A-Za-z0-9]{36,}"
    r"|github_pat_[A-Za-z0-9_]{50,}"
    r"|glpat-[\w-]{20,}"
    r"|xox[abeprs]-[\w-]{10,}"
    r"|AIza[\w-]{35}"
    r"|npm_[A-Za-z0-9]{36}"
    r"|pypi-[\w-]{50,}"
    r"|[rs]k_live_[A-Za-z0-9]{16,}"
    r"|sk-(?=[\w-]*\d)[\w-]{20,}"
    r"|eyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10,}"
    r")"
)
NAMED_VALUE = re.compile(
    r"(?:key|token|secret|passw(?:or)?d|passphrase|pwd|credential|auth)[\w.-]{0,64}[\"']?"
    r"(?:[ \t]*[:=][ \t]*|[ \t]+)"
    r"(?:\"([^\"\n]+)\"|'([^'\n]+)'|([^\s\"'`]+))",
    re.IGNORECASE,
)
NOT_A_SECRET = re.compile(
    r"\$[{(].*|<.*|https?://[\w.:-]+/?|[\w./~-]+\.(?:crt|json|key|pem|py|toml|txt|ya?ml)"
)
URL_PASSWORD = re.compile(r"://[^/\s:@]*:([^@\s/]+)@")


class Redactor:
    """Replace secrets that Latch knows about. Secrets it does not know stay visible."""

    def __init__(self, values: Iterable[str] = ()) -> None:
        forms: set[str] = set()
        for value in values:
            if len(value) >= MIN_LENGTH:
                escaped = (json.dumps(value), json.dumps(value, ensure_ascii=False))
                forms |= {value, *(form[1:-1] for form in escaped)}
        ordered = sorted(forms, key=len, reverse=True)
        self._values = re.compile("|".join(map(re.escape, ordered))) if ordered else None

    def __call__(self, text: str) -> str:
        if self._values is not None:
            text = self._values.sub(HIDDEN, text)
        return KNOWN_FORMATS.sub(HIDDEN, text)

    def hide_in(self, value: Any) -> Any:
        if isinstance(value, str):
            return self(value)
        if isinstance(value, list):
            return [self.hide_in(item) for item in value]
        if isinstance(value, dict):
            return {self.hide_in(key): self.hide_in(item) for key, item in value.items()}
        return value


def _looks_secret(value: str) -> bool:
    """Skip plain words, paths and addresses: hiding those would hide ordinary code."""
    word = value.strip(".:!?()")
    return not (word.isalpha() and word.islower() and len(word) < 16) and not (
        NOT_A_SECRET.fullmatch(value)
    )


def secret_values(text: str) -> Iterator[str]:
    """Find the values of passwords, keys and tokens in a settings file."""
    for match in NAMED_VALUE.finditer(text):
        quoted = match[1] or match[2]
        value = quoted or match[3].rstrip(",;")
        if _looks_secret(value):
            yield value
    for match in URL_PASSWORD.finditer(text):
        if _looks_secret(match[1]):
            yield match[1]


def read_secret_values(source: Path, names: Iterable[str]) -> set[str]:
    """Read secrets from files that stay out of the session, only to hide them elsewhere."""
    values: set[str] = set()
    for name in names:
        path = source / name
        if path.is_dir() and not path.is_symlink():
            values |= read_secret_values(path, os.listdir(path) if os.access(path, os.R_OK) else ())
            continue
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError:
            continue
        with os.fdopen(descriptor, "rb") as file:
            info = os.fstat(descriptor)
            if stat.S_ISREG(info.st_mode) and info.st_size <= MAX_FILE_BYTES:
                values.update(secret_values(file.read().decode("utf-8", "replace")))
    return values
