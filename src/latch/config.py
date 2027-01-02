import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

DEFAULT_MODEL = "deepseek-v4.1-flash"
DEFAULT_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_USAGE_URL = "https://opencode.ai/inference/go/v1/usage"
DEFAULT_MAX_STEPS = 20
DEFAULT_MAX_COST_USD = 0.50
DEFAULT_MAX_TIME_S = 300.0
DEFAULT_MAX_OUTPUT_TOKENS = 16384
DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000
DEFAULT_SANDBOX_IMAGE = "latch-bench/py312:dev"
DEFAULT_SANDBOX_RUNTIME = "docker"
API_KEY_ENV = "OPENCODE_API_KEY"
STATE_DIR_ENV = "LATCH_STATE_DIR"

ENV_SETTINGS: dict[str, str] = {
    "model": "LATCH_MODEL",
    "base_url": "LATCH_BASE_URL",
    "max_steps": "LATCH_MAX_STEPS",
    "max_cost_usd": "LATCH_MAX_COST_USD",
    "max_time_s": "LATCH_MAX_TIME_S",
    "max_output_tokens": "LATCH_MAX_OUTPUT_TOKENS",
    "temperature": "LATCH_TEMPERATURE",
    "reasoning_effort": "LATCH_REASONING_EFFORT",
    "sandbox_image": "LATCH_SANDBOX_IMAGE",
    "sandbox_runtime": "LATCH_SANDBOX_RUNTIME",
    "context_window_tokens": "LATCH_CONTEXT_WINDOW_TOKENS",
    "clearing_enabled": "LATCH_CLEARING_ENABLED",
    "compaction_enabled": "LATCH_COMPACTION_ENABLED",
    "doom_loop_enabled": "LATCH_DOOM_LOOP_ENABLED",
}


def default_state_dir() -> Path:
    override = os.environ.get(STATE_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".local" / "state" / "latch"


def default_config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "latch" / "config.toml"


class ConfigError(RuntimeError):
    pass


def check_base_url(base_url: str) -> str:
    try:
        parts = urlsplit(base_url)
        valid = parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        valid = False
    if not valid:
        raise ConfigError("base_url must be an http or https address")
    if parts.username is not None or parts.password is not None:
        raise ConfigError("base_url must not contain a user name or password")
    return base_url


def usage_url_for(base_url: str) -> str:
    """Return where to check the usage limit. Only OpenCode Go has such an address."""
    return DEFAULT_USAGE_URL if base_url.rstrip("/") == DEFAULT_BASE_URL else ""


@dataclass(frozen=True)
class Settings:
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    max_steps: int = DEFAULT_MAX_STEPS
    max_cost_usd: float = DEFAULT_MAX_COST_USD
    max_time_s: float = DEFAULT_MAX_TIME_S
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    temperature: float | None = None
    reasoning_effort: str | None = None
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE
    sandbox_runtime: str = DEFAULT_SANDBOX_RUNTIME
    context_window_tokens: int = DEFAULT_CONTEXT_WINDOW_TOKENS
    clearing_enabled: bool = True
    compaction_enabled: bool = True
    doom_loop_enabled: bool = True

    def snapshot(self) -> dict[str, Any]:
        return {
            "provider": "opencode-go",
            "model": self.model,
            "base_url": self.base_url,
            "max_steps": self.max_steps,
            "max_cost_usd": self.max_cost_usd,
            "max_time_s": self.max_time_s,
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "sandbox_image": self.sandbox_image,
            "sandbox_runtime": self.sandbox_runtime,
            "context_window_tokens": self.context_window_tokens,
            "clearing_enabled": self.clearing_enabled,
            "compaction_enabled": self.compaction_enabled,
            "doom_loop_enabled": self.doom_loop_enabled,
        }


def _coerce(field_name: str, raw: Any, default: Any) -> Any:
    if field_name == "reasoning_effort":
        if raw is None or raw == "":
            return None
        if isinstance(raw, str):
            return raw
        raise ConfigError("reasoning_effort must be a string")
    if field_name == "temperature":
        if raw is None or raw == "":
            return None
        if isinstance(raw, bool):
            raise ConfigError("temperature must be a number")
        try:
            return float(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError("temperature must be a number") from exc
    if isinstance(default, bool):
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            lowered = raw.strip().lower()
            if lowered in ("1", "true", "yes", "on"):
                return True
            if lowered in ("0", "false", "no", "off"):
                return False
        raise ConfigError(f"{field_name} must be true or false")
    if isinstance(default, int):
        if isinstance(raw, bool):
            raise ConfigError(f"{field_name} must be an integer")
        try:
            return int(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{field_name} must be an integer") from exc
    if isinstance(default, float):
        if isinstance(raw, bool):
            raise ConfigError(f"{field_name} must be a number")
        try:
            return float(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{field_name} must be a number") from exc
    if isinstance(raw, str):
        return raw
    raise ConfigError(f"{field_name} must be a string")


def load_settings(
    config_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    env = os.environ if environ is None else environ
    values: dict[str, Any] = {}
    path = Path(config_path) if config_path is not None else default_config_path()
    if path.exists():
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError(f"Could not read config file {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"Config file {path} must contain a table")
        settings_fields = {field.name: field.default for field in fields(Settings)}
        for key, value in data.items():
            if key not in settings_fields:
                raise ConfigError(f"Unknown setting {key!r} in {path}")
            values[key] = _coerce(key, value, settings_fields[key])
    for field_name, env_name in ENV_SETTINGS.items():
        raw = env.get(env_name)
        if raw is None or raw == "":
            continue
        default = Settings().__dict__[field_name]
        values[field_name] = _coerce(field_name, raw, default)
    if "base_url" in values:
        check_base_url(values["base_url"])
    try:
        return Settings(**values)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid settings: {exc}") from exc


def read_api_key(environ: Mapping[str, str] | None = None) -> str:
    source = os.environ if environ is None else environ
    value = source.get(API_KEY_ENV, "").strip()
    if not value:
        raise ConfigError(
            f"{API_KEY_ENV} is not set. Export your OpenCode Go API key before running Latch."
        )
    return value
