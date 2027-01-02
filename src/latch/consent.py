import json
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

from latch.config import usage_url_for
from latch.private import write_private

CONSENTS_FILE = "consents.json"
# A change to this text makes Latch ask everyone again.
DATA_SENT = (
    "your messages, the contents of files the agent reads, the output of commands it runs, "
    "and your API key"
)


@dataclass(frozen=True)
class Consent:
    """What the user agreed to: this folder, these addresses, this data."""

    source: str
    addresses: tuple[str, ...]
    sends: str = DATA_SENT


def consent_for(source: Path, base_url: str) -> Consent:
    usage_url = usage_url_for(base_url)
    return Consent(str(source), (base_url.rstrip("/"), *([usage_url] if usage_url else [])))


def load_consents(state_dir: Path) -> list[Consent]:
    try:
        data = json.loads((state_dir / CONSENTS_FILE).read_text(encoding="utf-8"))
        return [
            Consent(str(item["source"]), tuple(map(str, item["addresses"])), str(item["sends"]))
            for item in data
        ]
    except (OSError, ValueError, TypeError, KeyError):
        return []


def save_consent(consent: Consent, state_dir: Path) -> None:
    consents = {*load_consents(state_dir), consent}
    ordered = sorted((asdict(item) for item in consents), key=lambda item: json.dumps(item))
    write_private(state_dir / CONSENTS_FILE, json.dumps(ordered, indent=2) + "\n")


def describe_consent(consent: Consent, state_dir: Path) -> str:
    """List what the user is asked to agree to."""
    address = consent.addresses[0]
    lines = [f"Provider: {address}"]
    parts = urlsplit(address)
    if parts.scheme == "http" and parts.hostname not in ("localhost", "127.0.0.1", "::1"):
        lines.append("Warning: this address is not encrypted, so others could read the data.")
    lines.append(f"Sent: {consent.sends}.")
    lines += [f"Usage checks: {url}" for url in consent.addresses[1:]]
    earlier = sorted(
        {item.addresses[0] for item in load_consents(state_dir) if item.source == consent.source}
        - {address}
    )
    if earlier:
        lines.append(f"For this folder you agreed before to: {', '.join(earlier)}")
    return "\n".join(lines)
