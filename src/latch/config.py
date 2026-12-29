import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "deepseek-v4.1-flash"
DEFAULT_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_USAGE_URL = "https://opencode.ai/inference/go/v1/usage"
DEFAULT_MAX_STEPS = 20
DEFAULT_MAX_COST_USD = 0.50
DEFAULT_MAX_TIME_S = 300.0
DEFAULT_MAX_OUTPUT_TOKENS = 2048
DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000
DEFAULT_SANDBOX_IMAGE = "latch-bench/py312:dev"
DEFAULT_SANDBOX_RUNTIME = "docker"
API_KEY_ENV = "OPENCODE_API_KEY"


def default_state_dir() -> Path:
    return Path.home() / ".local" / "state" / "latch"


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    max_steps: int = DEFAULT_MAX_STEPS
    max_cost_usd: float = DEFAULT_MAX_COST_USD
    max_time_s: float = DEFAULT_MAX_TIME_S
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    temperature: float | None = None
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
            "sandbox_image": self.sandbox_image,
            "sandbox_runtime": self.sandbox_runtime,
            "context_window_tokens": self.context_window_tokens,
            "clearing_enabled": self.clearing_enabled,
            "compaction_enabled": self.compaction_enabled,
            "doom_loop_enabled": self.doom_loop_enabled,
        }


def read_api_key(environ: Mapping[str, str] | None = None) -> str:
    source = os.environ if environ is None else environ
    value = source.get(API_KEY_ENV, "").strip()
    if not value:
        raise ConfigError(
            f"{API_KEY_ENV} is not set. Export your OpenCode Go API key before running Latch."
        )
    return value
