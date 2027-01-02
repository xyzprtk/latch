import json
import os
import re
import stat
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from latch.sandbox.admission import SOURCE_SUFFIXES

HIDDEN = "[hidden by Latch]"
MIN_LENGTH = 8
MAX_FILE_BYTES = 1_000_000

# Code often names the two key markers, so only real key lines between them count.
KEY_GAP = r"(?:\\[nrt]|[^A-Za-z]){0,60}?"
KNOWN_FORMATS = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"
    rf"(?:{KEY_GAP}[A-Za-z-]{{1,20}}: [^\n\"\\]{{0,100}}){{0,4}}"
    rf"(?:{KEY_GAP}[A-Za-z0-9+/=]{{40,}})+"
    rf"(?:(?:{KEY_GAP}[A-Za-z0-9+/=]{{1,39}}){{0,2}}{KEY_GAP}"
    r"-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----)?"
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
    r"|sk-(?=[\w-]*\d)(?=[\w-]*[A-Z])[\w-]{20,}"
    r"|eyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10,}"
    r")"
)
SECRET_NAMES = (
    "key",
    "keys",
    "token",
    "secret",
    "secrets",
    "password",
    "passwd",
    "pass",
    "pwd",
    "pw",
    "passphrase",
    "credential",
    "credentials",
)
# TOKEN_URL or KEY_FILE describe a secret, but do not hold it.
SETTING_NAMES = frozenset(
    ("algorithm", "class", "dir", "expire", "expires", "expiry", "file", "header", "host", "id")
    + ("length", "lifetime", "minutes", "model", "name", "path", "port", "prefix", "region")
    + ("seconds", "size", "timeout", "ttl", "type", "uri", "url", "validators")
)
QUOTED_VALUE = re.compile(
    r"(?<![\w.-])([\w.-]{1,100})[\"']?[ \t]*[:=][ \t]*(?:\"([^\"\n]+)\"|'([^'\n]+)')"
)
ENV_LINE = re.compile(r"(?:#\s*)?(?:export\s+|set\s+)?([^=\s\"']{1,200})\s*=\s*([^\s\"'].*)")
YAML_LINE = re.compile(r"(?:-\s+)?([^:#\s\"']{1,200}):\s+([^\s\"'].*)")
NETRC_PASSWORD = re.compile(r"(?:^|\s)password\s+(\S+)")
URL_PASSWORD = re.compile(r"://[^/\s:@]{0,200}:([^@\s/]+)@")
NOT_A_SECRET = re.compile(
    r"\$[{(].*|<.*|https?://.*"
    r"|[\w./~-]+\.(?:crt|json|key|pem|py|toml|txt|ya?ml)"
    r"|[a-z0-9_.~-]*(?:/[a-z0-9_.-]+)+/?"
    r"|[A-Za-z_]+(?:\.[A-Za-z_]+){2,}"
)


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


def _is_secret_name(name: str) -> bool:
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()
    parts = [part for part in re.split(r"[\W_]+", words) if part]
    if not parts or parts[-1] in SETTING_NAMES or "public" in parts:
        return False
    return parts[-1] == "auth" or any(part.endswith(SECRET_NAMES) for part in parts)


def _looks_secret(value: str) -> bool:
    """Skip plain words, paths and addresses: hiding those would hide ordinary code."""
    plain_word = value.isalpha() and (value.islower() or value.istitle()) and len(value) < 16
    return not plain_word and not NOT_A_SECRET.fullmatch(value)


def _named_values(text: str) -> Iterator[tuple[str, str]]:
    for match in QUOTED_VALUE.finditer(text):
        yield match[1], match[2] or match[3]
    for line in text.splitlines():
        found = ENV_LINE.match(line.strip()) or YAML_LINE.match(line.strip())
        if found:
            yield found[1], re.split(r"\s#", found[2])[0].rstrip(",; \t")


def secret_values(text: str, name: str = "") -> Iterator[str]:
    """Find the values of passwords, keys and tokens in a settings file."""
    values = [value for key, value in _named_values(text) if _is_secret_name(key)]
    values += URL_PASSWORD.findall(text)
    if name.endswith("netrc"):
        values += NETRC_PASSWORD.findall(text)
    if name in (".pgpass", ".htpasswd"):
        values += [line.rpartition(":")[2].strip() for line in text.splitlines()]
    yield from filter(_looks_secret, values)


def read_secret_values(source: Path, names: Iterable[str]) -> set[str]:
    """Read secrets from files that stay out of the session, only to hide them elsewhere."""
    values: set[str] = set()
    for name in names:
        path = source / name
        if path.suffix.lower() in SOURCE_SUFFIXES:
            continue
        if path.is_dir() and not path.is_symlink():
            if (path / "pyvenv.cfg").exists() or (path / "conda-meta").exists():
                continue
            values |= read_secret_values(path, os.listdir(path) if os.access(path, os.R_OK) else ())
            continue
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError:
            continue
        with os.fdopen(descriptor, "rb") as file:
            info = os.fstat(descriptor)
            if stat.S_ISREG(info.st_mode) and info.st_size <= MAX_FILE_BYTES:
                values.update(secret_values(file.read().decode("utf-8", "replace"), path.name))
    return values
