import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from latch.models.base import TokenUsage, UsageLimitError
from latch.models.pricing import calculate_cost_usd
from latch_bench.stats import request_cache_metrics
from latch_bench.task import TaskLimits

OPENCODE_PROVIDER = "opencode-go"
DEFAULT_IMAGE = "latch-bench/py312:dev"
PROXY_PORT = 8080
MAX_RETRY_WAIT_S = 120.0
DEFAULT_BINARY = Path.home() / ".opencode" / "bin" / "opencode"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "opencode"
PROXY_SCRIPT = Path(__file__).with_name("opencode_proxy.py")


def _is_usage_limit_error(message: str) -> bool:
    lowered = message.lower()
    return any(
        phrase in lowered
        for phrase in (
            "usage limit",
            "allowance",
            "subscription",
            "quota",
            "limit reached",
        )
    )


def _is_rate_limit_error(message: str) -> bool:
    lowered = message.lower().replace("_", " ").replace("-", " ")
    return any(
        phrase in lowered for phrase in ("rate limit", "too many requests", "429")
    )


def _retry_delay_s(event: dict[str, Any]) -> float:
    retry_at = event.get("nextRetryAt")
    timestamp = event.get("timestamp")
    if not isinstance(retry_at, (int, float)) or not isinstance(
        timestamp, (int, float)
    ):
        return 0.0
    return max(0.0, (retry_at - timestamp) / 1000)


@dataclass(frozen=True)
class OpenCodeRunResult:
    stop_reason: str
    steps: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    cost_usd: float
    wall_time_s: float
    tool_error_count: int
    session_id: str | None
    error: str | None
    uncached_input_tokens_per_request: float | None = None
    missed_reuse_tokens_per_request: float | None = None
    cost_incomplete: bool = False
    provider_wait_s: float = 0.0


def _step_request_usage(tokens: dict[str, Any]) -> tuple[int, int]:
    step_input = int(tokens.get("input") or 0)
    cache = tokens.get("cache")
    step_cached = 0
    step_cache_write = 0
    if isinstance(cache, dict):
        step_cached = int(cache.get("read") or 0)
        step_cache_write = int(cache.get("write") or 0)
    total_input = step_input + step_cached + step_cache_write
    return total_input, step_cached


async def _docker(
    args: list[str], *, timeout_s: float = 60.0
) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout_s)
    except TimeoutError:
        process.kill()
        await process.wait()
        return 124, "", f"command timed out: {args[:3]}"
    return (
        process.returncode if process.returncode is not None else 1,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


def _host_user() -> str:
    return f"{os.getuid()}:{os.getgid()}"


def opencode_version(binary: Path | None = None) -> str:
    path = binary or DEFAULT_BINARY
    if not path.exists() and shutil.which("opencode"):
        path = Path(shutil.which("opencode") or "")
    if not path.exists():
        return "missing"
    try:
        result = subprocess.run(
            [str(path), "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return result.stdout.strip() or "unknown"


class OpenCodeEnvironment:
    def __init__(
        self,
        *,
        api_key: str,
        runtime: str = "docker",
        image: str = DEFAULT_IMAGE,
        binary: Path | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.api_key = api_key
        self.runtime = runtime
        self.image = image
        self.binary = Path(
            binary
            or os.environ.get("LATCH_OPENCODE_BINARY")
            or (shutil.which("opencode") or str(DEFAULT_BINARY))
        )
        self.cache_dir = Path(
            cache_dir
            or os.environ.get("LATCH_OPENCODE_CACHE")
            or str(DEFAULT_CACHE_DIR)
        )
        suffix = uuid.uuid4().hex[:10]
        self.network_name = f"latch-opencode-net-{suffix}"
        self.proxy_name = f"latch-opencode-proxy-{suffix}"
        self.started = False

    async def start(self) -> None:
        if self.started:
            return
        if shutil.which(self.runtime) is None:
            raise RuntimeError(f"container runtime {self.runtime!r} is not installed")
        if not self.binary.exists():
            raise RuntimeError(f"OpenCode binary not found: {self.binary}")
        code, _out, err = await _docker(
            [self.runtime, "network", "create", "--internal", self.network_name]
        )
        if code != 0:
            raise RuntimeError(f"could not create OpenCode network: {err[:300]}")
        env_path = ""
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", prefix="latch-opencode-env-", delete=False
            ) as env_file:
                env_file.write(f"OPENCODE_API_KEY={self.api_key}\n")
                env_path = env_file.name
            os.chmod(env_path, 0o600)
            code, _out, err = await _docker(
                [
                    self.runtime,
                    "run",
                    "-d",
                    "--rm",
                    "--name",
                    self.proxy_name,
                    "--network",
                    self.network_name,
                    "--user",
                    _host_user(),
                    "--read-only",
                    "--tmpfs",
                    "/tmp:rw,size=32m",
                    "--env-file",
                    env_path,
                    "-v",
                    f"{PROXY_SCRIPT}:/latch_proxy.py:ro,z",
                    self.image,
                    "python3",
                    "/latch_proxy.py",
                ],
                timeout_s=30.0,
            )
        finally:
            if env_path:
                with contextlib.suppress(OSError):
                    os.unlink(env_path)
        if code != 0:
            await self.stop()
            raise RuntimeError(f"could not start OpenCode proxy: {err[:300]}")
        code, _out, err = await _docker(
            [self.runtime, "network", "connect", "bridge", self.proxy_name]
        )
        if code != 0:
            await self.stop()
            raise RuntimeError(f"could not connect proxy to bridge: {err[:300]}")
        for _ in range(100):
            code, _out, _err = await _docker(
                [
                    self.runtime,
                    "exec",
                    self.proxy_name,
                    "python3",
                    "-c",
                    "import urllib.request; urllib.request.urlopen("
                    "'http://127.0.0.1:8080/health', timeout=1)",
                ],
                timeout_s=5.0,
            )
            if code == 0:
                self.started = True
                return
            await asyncio.sleep(0.1)
        await self.stop()
        raise RuntimeError("OpenCode proxy did not become healthy")

    async def stop(self) -> None:
        await _docker([self.runtime, "rm", "-f", self.proxy_name], timeout_s=15.0)
        await _docker([self.runtime, "network", "rm", self.network_name], timeout_s=15.0)
        self.started = False

    def _model_config(self, model: str) -> dict[str, object] | None:
        models_cache = self.cache_dir / "models.json"
        if not models_cache.exists():
            return None
        try:
            catalog = json.loads(models_cache.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        provider = catalog.get(OPENCODE_PROVIDER)
        if not isinstance(provider, dict):
            return None
        models = provider.get("models")
        if not isinstance(models, dict):
            return None
        entry = models.get(model)
        if not isinstance(entry, dict):
            return None
        config: dict[str, object] = {}
        name = entry.get("name")
        if isinstance(name, str):
            config["name"] = name
        limit = entry.get("limit")
        if isinstance(limit, dict):
            config["limit"] = limit
        capabilities: dict[str, object] = {}
        if isinstance(entry.get("tool_call"), bool):
            capabilities["tools"] = entry["tool_call"]
        modalities = entry.get("modalities")
        if isinstance(modalities, dict):
            for key in ("input", "output"):
                values = modalities.get(key)
                if isinstance(values, list):
                    capabilities[key] = [str(value) for value in values]
        if entry.get("reasoning") is True:
            effort_values: list[str] = []
            options = entry.get("reasoning_options")
            if isinstance(options, list):
                for option in options:
                    if (
                        isinstance(option, dict)
                        and option.get("type") == "effort"
                        and isinstance(option.get("values"), list)
                    ):
                        effort_values.extend(str(v) for v in option["values"])
            reasoning: dict[str, object] = {"supported": True}
            if effort_values:
                reasoning["effort"] = effort_values
            capabilities["reasoning"] = reasoning
        if capabilities:
            config["capabilities"] = capabilities
        return config

    def _prepare_home(
        self, home_dir: Path, *, model: str, effort: str | None
    ) -> None:
        if home_dir.exists():
            shutil.rmtree(home_dir)
        config_dir = home_dir / "config" / "opencode"
        cache_dir = home_dir / "cache" / "opencode"
        config_dir.mkdir(parents=True)
        cache_dir.mkdir(parents=True)
        (home_dir / "data").mkdir()
        (home_dir / "state").mkdir()
        models_cache = self.cache_dir / "models.json"
        if models_cache.exists():
            shutil.copy(models_cache, cache_dir / "models.json")
        for name in ("package.json", "bun.lock", "version"):
            source = self.cache_dir / name
            if source.exists():
                shutil.copy(source, cache_dir / name)
        plugins_dir = config_dir / "plugins"
        plugins_dir.mkdir()
        plugin_path = plugins_dir / "disable-title.ts"
        plugin_path.write_text(
            'import { Plugin } from "@opencode/plugin"\n\n'
            "export default Plugin.define({\n"
            '  id: "latch-disable-title",\n'
            "  async setup(ctx) {\n"
            '    await ctx.session.hook("title", (event) => {\n'
            '      event.result = "Benchmark trial"\n'
            "    })\n"
            "  },\n"
            "})\n",
            encoding="utf-8",
        )
        provider_config: dict[str, object] = {
            "settings": {
                "baseURL": f"http://{self.proxy_name}:{PROXY_PORT}/v1",
                "apiKey": "latch-proxy-placeholder",
            }
        }
        model_config = self._model_config(model)
        if model_config is not None:
            provider_config["models"] = {model: model_config}
        config = {
            "$schema": "https://opencode.ai/config.json",
            "plugins": ["./plugins/disable-title.ts"],
            "providers": {OPENCODE_PROVIDER: provider_config},
        }
        (config_dir / "opencode.jsonc").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )

    async def run_trial(
        self,
        *,
        workspace: Path,
        home_dir: Path,
        model: str,
        reasoning_effort: str | None,
        instruction: str,
        limits: TaskLimits,
    ) -> OpenCodeRunResult:
        if not self.started:
            raise RuntimeError("OpenCodeEnvironment is not started")
        self._prepare_home(home_dir, model=model, effort=reasoning_effort)
        model_ref = f"{OPENCODE_PROVIDER}/{model}"
        if reasoning_effort:
            model_ref += f"#{reasoning_effort}"
        container_name = f"latch-opencode-{uuid.uuid4().hex[:12]}"
        node_modules = self.cache_dir / "node_modules"
        command = [
            self.runtime,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            self.network_name,
            "--user",
            _host_user(),
            "--read-only",
            "--init",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--workdir",
            "/workspace",
            "--memory",
            "1g",
            "--cpus",
            "2",
            "--pids-limit",
            "512",
            "--tmpfs",
            "/tmp:rw,size=64m",
            "-v",
            f"{workspace.resolve()}:/workspace:z",
            "-v",
            f"{home_dir.resolve()}:/opencode-home:z",
            "-v",
            f"{self.binary.resolve()}:/usr/local/bin/opencode:ro,z",
            "-e",
            "HOME=/opencode-home",
            "-e",
            "XDG_CONFIG_HOME=/opencode-home/config",
            "-e",
            "XDG_CACHE_HOME=/opencode-home/cache",
            "-e",
            "XDG_DATA_HOME=/opencode-home/data",
            "-e",
            "XDG_STATE_HOME=/opencode-home/state",
            "-e",
            "OPENCODE_DISABLE_AUTOUPDATE=1",
            "-e",
            "OPENCODE_DISABLE_MODELS_FETCH=1",
        ]
        if (self.cache_dir / "models.json").exists():
            command.extend(
                [
                    "-e",
                    "OPENCODE_MODELS_PATH=/opencode-home/cache/opencode/models.json",
                ]
            )
        if node_modules.exists():
            command.extend(
                [
                    "-v",
                    f"{node_modules.resolve()}:/opencode-home/cache/opencode/node_modules:ro,z",
                ]
            )
        command.extend(
            [
                self.image,
                "/usr/local/bin/opencode",
                "run",
                "--standalone",
                "--format",
                "json",
                "--archived",
                "--auto",
                "--model",
                model_ref,
                instruction,
            ]
        )
        started = time.monotonic()
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=64 * 1024 * 1024,
        )
        assert process.stdout is not None and process.stderr is not None
        stderr_task = asyncio.create_task(process.stderr.read())
        events_path = home_dir.parent / "opencode-events.jsonl"
        steps = 0
        input_tokens = 0
        output_tokens = 0
        cached_tokens = 0
        cost_usd = 0.0
        tool_error_count = 0
        request_cache_usage: list[tuple[int, int]] = []
        session_id: str | None = None
        stop_reason: str | None = None
        error: str | None = None
        cost_incomplete = False
        in_reply = False
        provider_wait_s = 0.0
        last_event_error: str | None = None
        usage_limit_message: str | None = None
        deadline = started + limits.timeout_s

        async def read_lines() -> None:
            nonlocal steps, input_tokens, output_tokens, cached_tokens, cost_usd
            nonlocal tool_error_count, session_id, stop_reason, error
            nonlocal last_event_error, usage_limit_message
            nonlocal cost_incomplete, in_reply, provider_wait_s, deadline
            assert process.stdout is not None
            with events_path.open("w", encoding="utf-8") as handle:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        stop_reason = "max_time"
                        cost_incomplete = in_reply
                        return
                    try:
                        line_bytes = await asyncio.wait_for(
                            process.stdout.readline(), timeout=remaining
                        )
                    except TimeoutError:
                        stop_reason = "max_time"
                        cost_incomplete = in_reply
                        return
                    if not line_bytes:
                        return
                    line = line_bytes.decode("utf-8", errors="replace")
                    handle.write(line)
                    handle.flush()
                    stripped = line.strip()
                    if not stripped.startswith("{"):
                        continue
                    try:
                        event = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    if isinstance(event.get("sessionID"), str):
                        session_id = event["sessionID"]
                    event_type = event.get("type")
                    if event_type == "step_start":
                        in_reply = True
                    elif event_type == "step_finish":
                        in_reply = False
                    raw_error = event.get("error")
                    if isinstance(raw_error, dict):
                        detail = " ".join(
                            str(value)
                            for value in (
                                raw_error.get("type"),
                                raw_error.get("message"),
                            )
                            if value
                        )
                    elif raw_error is not None:
                        detail = str(raw_error)
                    else:
                        detail = ""
                    if event_type in ("error", "retry") and detail:
                        last_event_error = detail[:500]
                        retry_delay = (
                            _retry_delay_s(event) if event_type == "retry" else 0.0
                        )
                        if (
                            _is_usage_limit_error(detail)
                            or retry_delay > MAX_RETRY_WAIT_S
                        ):
                            usage_limit_message = detail[:500]
                            stop_reason = "usage_limit"
                            return
                        if event_type == "error" and _is_rate_limit_error(detail):
                            stop_reason = "infra_error"
                            error = detail[:500]
                            return
                        provider_wait_s += retry_delay
                        deadline += retry_delay
                    part = event.get("part")
                    if not isinstance(part, dict):
                        continue
                    if event_type == "step_finish":
                        steps += 1
                        tokens = part.get("tokens")
                        if isinstance(tokens, dict):
                            step_output = int(tokens.get("output") or 0)
                            step_reasoning = int(tokens.get("reasoning") or 0)
                            total_input, step_cached = _step_request_usage(tokens)
                            request_cache_usage.append((total_input, step_cached))
                            input_tokens += total_input
                            output_tokens += step_output + step_reasoning
                            cached_tokens += step_cached
                            event_timestamp = event.get("timestamp")
                            event_time = (
                                datetime.fromtimestamp(
                                    event_timestamp / 1000, tz=UTC
                                )
                                if isinstance(event_timestamp, (int, float))
                                else None
                            )
                            cost_usd += calculate_cost_usd(
                                model,
                                TokenUsage(
                                    input_tokens=total_input,
                                    output_tokens=step_output + step_reasoning,
                                    cached_tokens=step_cached,
                                ),
                                at=event_time,
                            )
                        if steps >= limits.max_steps:
                            stop_reason = "max_steps"
                            return
                        if cost_usd >= limits.max_cost_usd:
                            stop_reason = "max_cost"
                            return
                    elif event_type in ("tool", "tool_use"):
                        state = part.get("state")
                        if isinstance(state, dict) and state.get("status") in (
                            "error",
                            "failed",
                        ):
                            tool_error_count += 1

        try:
            await read_lines()
            if stop_reason is not None:
                await _docker(
                    [self.runtime, "rm", "-f", container_name], timeout_s=10.0
                )
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(process.wait(), timeout=5.0)
            else:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(process.wait(), timeout=10.0)
        except asyncio.CancelledError:
            await _docker([self.runtime, "rm", "-f", container_name], timeout_s=10.0)
            with contextlib.suppress(Exception):
                process.kill()
            raise
        except Exception as exc:
            await _docker([self.runtime, "rm", "-f", container_name], timeout_s=10.0)
            with contextlib.suppress(Exception):
                process.kill()
            stop_reason = "infra_error"
            error = f"OpenCode run failed: {type(exc).__name__}: {exc}"[:1000]
        finally:
            stderr_bytes = b""
            with contextlib.suppress(Exception):
                stderr_bytes = await asyncio.wait_for(stderr_task, timeout=2.0)
            stderr_text = stderr_bytes.decode("utf-8", errors="replace")
            with contextlib.suppress(OSError):
                (home_dir.parent / "opencode-stderr.txt").write_text(
                    stderr_text, encoding="utf-8"
                )
        wall_time_s = time.monotonic() - started
        if usage_limit_message is not None:
            raise UsageLimitError(
                f"OpenCode Go usage limit reached: {usage_limit_message}"
            )
        code = process.returncode if process.returncode is not None else 1
        if stop_reason is None:
            if code == 0:
                stop_reason = "completed"
            elif steps == 0:
                stop_reason = "infra_error"
                error = (
                    stderr_text[:1000]
                    or last_event_error
                    or f"opencode exited with code {code}"
                )
            else:
                stop_reason = "model_error"
                error = (
                    stderr_text[:1000]
                    or last_event_error
                    or f"opencode exited with code {code}"
                )
        uncached_per_request, missed_per_request = request_cache_metrics(
            request_cache_usage
        )
        return OpenCodeRunResult(
            stop_reason=stop_reason,
            steps=steps,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            cost_usd=cost_usd,
            wall_time_s=wall_time_s,
            tool_error_count=tool_error_count,
            session_id=session_id,
            error=error,
            uncached_input_tokens_per_request=uncached_per_request,
            missed_reuse_tokens_per_request=missed_per_request,
            cost_incomplete=cost_incomplete,
            provider_wait_s=provider_wait_s,
        )
