import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import latch.cli as cli
from latch.models.base import RetryableModelError
from latch.models.scripted import ScriptedModel, ScriptedReply, tool_call
from latch.sandbox.local import LocalSandbox


class FakeContainerSandbox:
    kwargs_seen: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        type(self).kwargs_seen.append(kwargs)
        self.workspace = Path(kwargs["workspace"])
        self.artifacts_dir = Path(kwargs["artifacts_dir"])
        self._inner = LocalSandbox(self.workspace)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    async def start(self) -> None:
        return None

    async def exec(self, command: str, timeout_s: float):  # type: ignore[no-untyped-def]
        return await self._inner.exec(command, timeout_s)

    async def read_file(self, path: str) -> bytes:
        return await self._inner.read_file(path)

    async def write_file(self, path: str, data: bytes) -> None:
        await self._inner.write_file(path, data)

    async def state_hash(self) -> str:
        return await self._inner.state_hash()

    async def close(self) -> None:
        await self._inner.close()


class FakeClient:
    replies: list[object] = []
    kwargs_seen: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        type(self).kwargs_seen.append(kwargs)
        self._inner = ScriptedModel(list(type(self).replies))

    def complete(self, request):  # type: ignore[no-untyped-def]
        return self._inner.complete(request)

    async def aclose(self) -> None:
        return None


def _invoke(
    tmp_path: Path,
    source: Path,
    args: list[str],
    *,
    api_key: str = "test-key",
    input_text: str = "y\n",
):  # type: ignore[no-untyped-def]
    runner = CliRunner()
    return runner.invoke(
        cli.app,
        [
            "run",
            "say hello",
            "--path",
            str(source),
            "--state-dir",
            str(tmp_path / "state"),
            *args,
        ],
        env={"OPENCODE_API_KEY": api_key},
        input=input_text,
    )


def test_cli_runs_with_sqlite_store_and_untouched_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n", encoding="utf-8")
    FakeClient.replies = [ScriptedReply(text="Hello from Latch")]
    FakeClient.kwargs_seen = []
    FakeContainerSandbox.kwargs_seen = []
    monkeypatch.setattr(cli, "OpenAIChatClient", FakeClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)

    result = _invoke(tmp_path, source, ["--max-steps", "3"])
    assert result.exit_code == 0, result.output
    assert "Hello from Latch" in result.output
    assert "Stop: completed" in result.output
    db = tmp_path / "state" / "latch.db"
    assert db.exists()
    conn = sqlite3.connect(db)
    payloads = [
        row[0] for row in conn.execute("SELECT payload FROM events ORDER BY session_id, seq")
    ]
    conn.close()
    text = "\n".join(payloads)
    assert "Hello from Latch" in text
    assert "test-key" not in text
    assert b"test-key" not in db.read_bytes()
    assert FakeClient.kwargs_seen[0]["api_key"] == "test-key"
    assert (source / "app.py").read_text(encoding="utf-8") == "x = 1\n"
    assert sorted(path.name for path in source.iterdir()) == ["app.py"]
    assert FakeContainerSandbox.kwargs_seen[0]["image"] == "latch-bench/py312:dev"


def test_cli_retries_a_rate_limited_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RateLimitedOnceClient(FakeClient):
        failures = 1

        async def complete(self, request):  # type: ignore[no-untyped-def]
            if type(self).failures:
                type(self).failures -= 1
                raise RetryableModelError("rate limited", retry_after=0.0)
            async for event in self._inner.complete(request):
                yield event

    source = tmp_path / "repo"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n", encoding="utf-8")
    FakeClient.replies = [ScriptedReply(text="Hello after retry")]
    monkeypatch.setattr(cli, "OpenAIChatClient", RateLimitedOnceClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)

    result = _invoke(tmp_path, source, ["--max-steps", "3"])

    assert result.exit_code == 0, result.output
    assert "Hello after retry" in result.output
    assert RateLimitedOnceClient.failures == 0


def test_cli_tool_edit_and_apply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    (source / "app.py").write_text("old\n", encoding="utf-8")
    FakeClient.replies = [
        ScriptedReply(
            tool_calls=[
                tool_call(
                    "write_file",
                    {"path": "new.txt", "content": "created\n"},
                    call_id="c1",
                )
            ],
            finish_reason="tool_calls",
        ),
        ScriptedReply(text="done"),
    ]
    monkeypatch.setattr(cli, "OpenAIChatClient", FakeClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)

    result = _invoke(tmp_path, source, ["--apply"])
    assert result.exit_code == 0, result.output
    assert (source / "new.txt").read_text(encoding="utf-8") == "created\n"
    assert "Applied 1 changed paths" in result.output


def test_cli_missing_api_key_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    result = runner.invoke(cli.app, ["run", "hi"], env={"OPENCODE_API_KEY": ""})
    assert result.exit_code == 1
    assert "OPENCODE_API_KEY" in result.output


def test_cli_non_completed_run_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from latch.models.base import ProviderError

    source = tmp_path / "repo"
    source.mkdir()
    FakeClient.replies = [ProviderError("bad request", status_code=400)]
    monkeypatch.setattr(cli, "OpenAIChatClient", FakeClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)

    result = _invoke(tmp_path, source, [])
    assert result.exit_code == 1
    assert "Run stopped: model_error" in result.output


def test_cli_sandbox_start_error_is_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from latch.sandbox.base import SandboxInfraError

    source = tmp_path / "repo"
    source.mkdir()

    class BrokenSandbox(FakeContainerSandbox):
        async def start(self) -> None:
            raise SandboxInfraError("docker is not running")

    monkeypatch.setattr(cli, "ContainerSandbox", BrokenSandbox)
    result = _invoke(tmp_path, source, [])
    assert result.exit_code == 1
    assert "docker is not running" in result.output


def test_cli_eval_report_prints_and_writes_markdown(tmp_path: Path) -> None:
    from latch_bench.runner import TrialRecord

    record = TrialRecord(
        task_id="demo-task",
        family="write_tests",
        split="dev",
        trial=1,
        configuration="full",
        fingerprint="fp",
        uncommitted=False,
        status="complete",
        passed=True,
        component_scores={},
        failure_category=None,
        stop_reason="completed",
        recorded_at=datetime.now(UTC),
    )
    results = tmp_path / "trials.jsonl"
    results.write_text(record.model_dump_json() + "\n", encoding="utf-8")
    output = tmp_path / "report.md"
    html_output = tmp_path / "report.html"
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        [
            "eval",
            "report",
            "--results",
            str(results),
            "--config",
            "full",
            "--output",
            str(output),
            "--html",
            str(html_output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Latch benchmark report" in result.output
    assert "demo-task" in result.output
    assert output.exists()
    assert "Pass rate:" in output.read_text(encoding="utf-8")
    assert html_output.exists()
    html_text = html_output.read_text(encoding="utf-8")
    assert html_text.startswith("<!doctype html>")
    assert "demo-task" in html_text
    assert "Trace events are not available" in html_text


def test_cli_resume_uses_same_workspace_and_new_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n", encoding="utf-8")
    FakeContainerSandbox.kwargs_seen = []
    FakeClient.kwargs_seen = []
    FakeClient.replies = [
        ScriptedReply(
            tool_calls=[
                tool_call(
                    "write_file",
                    {"path": "new.txt", "content": "created\n"},
                    call_id="c1",
                )
            ],
            finish_reason="tool_calls",
        ),
        RuntimeError("simulated crash"),
    ]
    monkeypatch.setattr(cli, "OpenAIChatClient", FakeClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)
    crashed = _invoke(tmp_path, source, [])
    assert crashed.exit_code != 0
    assert not (source / "new.txt").exists()

    db = tmp_path / "state" / "latch.db"
    conn = sqlite3.connect(db)
    session_id = conn.execute("SELECT DISTINCT session_id FROM events").fetchone()[0]
    event_types = [
        row[0] for row in conn.execute("SELECT event_type FROM events ORDER BY seq")
    ]
    conn.close()
    assert "session_finished" not in event_types
    workspace = tmp_path / "state" / "sessions" / session_id / "workspace"
    assert (workspace / "new.txt").read_text(encoding="utf-8") == "created\n"

    FakeClient.replies = [ScriptedReply(text="resumed and finished")]
    runner = CliRunner()
    resumed = runner.invoke(
        cli.app,
        [
            "resume",
            session_id,
            "--state-dir",
            str(tmp_path / "state"),
            "--apply",
        ],
        env={"OPENCODE_API_KEY": "test-key"},
    )
    assert resumed.exit_code == 0, resumed.output
    assert "resumed and finished" in resumed.output
    assert "Applied 1 changed paths" in resumed.output
    assert (source / "new.txt").read_text(encoding="utf-8") == "created\n"
    assert len(FakeContainerSandbox.kwargs_seen) == 2
    assert FakeContainerSandbox.kwargs_seen[0]["workspace"] == workspace
    assert FakeContainerSandbox.kwargs_seen[1]["workspace"] == workspace

    again = runner.invoke(
        cli.app,
        ["resume", session_id, "--state-dir", str(tmp_path / "state")],
        env={"OPENCODE_API_KEY": "test-key"},
    )
    assert again.exit_code == 1
    assert "Session already completed." in again.output


def test_cli_first_run_confirmation_is_required_once_per_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n", encoding="utf-8")
    FakeClient.replies = [ScriptedReply(text="ok")]
    monkeypatch.setattr(cli, "OpenAIChatClient", FakeClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)
    runner = CliRunner()
    args = [
        "run",
        "say hello",
        "--path",
        str(source),
        "--state-dir",
        str(tmp_path / "state"),
    ]
    denied = runner.invoke(cli.app, args, env={"OPENCODE_API_KEY": "k"}, input="n\n")
    assert denied.exit_code == 1
    assert "First run for" in denied.output
    assert str(source.resolve()) in denied.output
    assert not (tmp_path / "state" / "latch.db").exists()

    FakeClient.replies = [ScriptedReply(text="ok")]
    accepted = runner.invoke(cli.app, args, env={"OPENCODE_API_KEY": "k"}, input="y\n")
    assert accepted.exit_code == 0, accepted.output
    confirmations = tmp_path / "state" / "confirmed_directories.json"
    assert str(source.resolve()) in confirmations.read_text(encoding="utf-8")

    FakeClient.replies = [ScriptedReply(text="ok again")]
    second = runner.invoke(cli.app, args, env={"OPENCODE_API_KEY": "k"}, input="")
    assert second.exit_code == 0, second.output
    assert "First run for" not in second.output


def test_cli_loads_model_from_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    config_home = tmp_path / "config"
    (config_home / "latch").mkdir(parents=True)
    (config_home / "latch" / "config.toml").write_text(
        'model = "glm-5.3-flash"\nmax_steps = 2\n', encoding="utf-8"
    )
    FakeClient.replies = [ScriptedReply(text="configured")]
    monkeypatch.setattr(cli, "OpenAIChatClient", FakeClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        [
            "run",
            "say hello",
            "--path",
            str(source),
            "--state-dir",
            str(tmp_path / "state"),
        ],
        env={"OPENCODE_API_KEY": "k", "XDG_CONFIG_HOME": str(config_home)},
        input="y\n",
    )
    assert result.exit_code == 0, result.output
    conn = sqlite3.connect(tmp_path / "state" / "latch.db")
    payload = conn.execute(
        "SELECT payload FROM events WHERE event_type = 'session_started'"
    ).fetchone()[0]
    conn.close()
    import json

    assert json.loads(payload)["config"]["model"] == "glm-5.3-flash"
    assert "configured" in result.output


def test_cli_trace_prints_timeline_and_missing_session_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n", encoding="utf-8")
    FakeClient.replies = [ScriptedReply(text="hello trace")]
    monkeypatch.setattr(cli, "OpenAIChatClient", FakeClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)
    result = _invoke(tmp_path, source, [])
    assert result.exit_code == 0, result.output
    conn = sqlite3.connect(tmp_path / "state" / "latch.db")
    session_id = conn.execute("SELECT DISTINCT session_id FROM events").fetchone()[0]
    conn.close()
    runner = CliRunner()
    traced = runner.invoke(
        cli.app,
        ["trace", session_id, "--state-dir", str(tmp_path / "state")],
    )
    assert traced.exit_code == 0, traced.output
    assert f"Session {session_id}" in traced.output
    assert "step 1" in traced.output
    assert "in=" in traced.output and "cost=$" in traced.output
    assert "Summary: stop=completed" in traced.output

    missing = runner.invoke(
        cli.app,
        ["trace", "nope", "--state-dir", str(tmp_path / "state")],
    )
    assert missing.exit_code == 1
    assert "No session found" in missing.output


def test_cli_chat_streams_replies_shows_diff_and_applies_after_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n", encoding="utf-8")
    FakeClient.replies = [
        ScriptedReply(
            tool_calls=[
                tool_call(
                    "write_file",
                    {"path": "new.txt", "content": "created\n"},
                    call_id="c1",
                )
            ],
            finish_reason="tool_calls",
        ),
        ScriptedReply(text="chat finished"),
    ]
    monkeypatch.setattr(cli, "OpenAIChatClient", FakeClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        [
            "chat",
            "create a file",
            "--path",
            str(source),
            "--state-dir",
            str(tmp_path / "state"),
        ],
        env={"OPENCODE_API_KEY": "k"},
        input="y\na\ny\n",
    )
    assert result.exit_code == 0, result.output
    assert "chat finished" in result.output
    assert "Permission required for tool write_file" in result.output
    assert "Always-allow pattern:" in result.output
    assert "new.txt" in result.output
    assert "Applied 1 changed paths" in result.output
    assert (source / "new.txt").read_text(encoding="utf-8") == "created\n"
    saved = tmp_path / "state" / "permissions.json"
    assert saved.exists()
    assert '"tool": "write_file"' in saved.read_text(encoding="utf-8")
    assert '"outcome": "allow"' in saved.read_text(encoding="utf-8")

    FakeClient.replies = [ScriptedReply(text="second chat")]
    second = runner.invoke(
        cli.app,
        [
            "chat",
            "again",
            "--path",
            str(source),
            "--state-dir",
            str(tmp_path / "state"),
        ],
        env={"OPENCODE_API_KEY": "k"},
        input="",
    )
    assert second.exit_code == 0, second.output
    assert "Saved permission rules:" in second.output
    assert "allow:write_file" in second.output
    assert "second chat" in second.output


def test_cli_chat_does_not_apply_when_user_declines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n", encoding="utf-8")
    FakeClient.replies = [
        ScriptedReply(
            tool_calls=[
                tool_call(
                    "write_file",
                    {"path": "new.txt", "content": "created\n"},
                    call_id="c1",
                )
            ],
            finish_reason="tool_calls",
        ),
        ScriptedReply(text="finished"),
    ]
    monkeypatch.setattr(cli, "OpenAIChatClient", FakeClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        [
            "chat",
            "create a file",
            "--path",
            str(source),
            "--state-dir",
            str(tmp_path / "state"),
        ],
        env={"OPENCODE_API_KEY": "k"},
        input="y\ny\nn\n",
    )
    assert result.exit_code == 0, result.output
    assert "Changes kept in session copy" in result.output
    assert not (source / "new.txt").exists()
    state = tmp_path / "state"
    workspaces = list((state / "sessions").glob("*/workspace/new.txt"))
    assert len(workspaces) == 1
    assert workspaces[0].read_text(encoding="utf-8") == "created\n"


class QueuedFakeClient:
    items: list[object] = []
    kwargs_seen: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        type(self).kwargs_seen.append(kwargs)
        item = type(self).items.pop(0)
        self._inner = ScriptedModel([item])

    def complete(self, request):  # type: ignore[no-untyped-def]
        return self._inner.complete(request)

    async def aclose(self) -> None:
        return None


def test_cli_chat_supports_multiple_turns_in_one_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n", encoding="utf-8")
    QueuedFakeClient.items = [
        ScriptedReply(text="first reply"),
        ScriptedReply(text="second reply"),
    ]
    monkeypatch.setattr(cli, "OpenAIChatClient", QueuedFakeClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        [
            "chat",
            "first question",
            "--path",
            str(source),
            "--state-dir",
            str(tmp_path / "state"),
        ],
        env={"OPENCODE_API_KEY": "k"},
        input="y\nsecond question\n",
    )
    assert result.exit_code == 0, result.output
    assert "first reply" in result.output
    assert "second reply" in result.output
    conn = sqlite3.connect(tmp_path / "state" / "latch.db")
    session_ids = [row[0] for row in conn.execute("SELECT DISTINCT session_id FROM events")]
    users = [
        json.loads(row[0])["text"]
        for row in conn.execute(
            "SELECT payload FROM events WHERE event_type = 'user_message' ORDER BY seq"
        )
    ]
    conn.close()
    assert len(session_ids) == 1
    assert users == ["first question", "second question"]


def test_cli_chat_survives_cancelled_turn_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    (source / "app.py").write_text("x = 1\n", encoding="utf-8")
    QueuedFakeClient.items = [KeyboardInterrupt(), ScriptedReply(text="recovered")]
    monkeypatch.setattr(cli, "OpenAIChatClient", QueuedFakeClient)
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        [
            "chat",
            "first question",
            "--path",
            str(source),
            "--state-dir",
            str(tmp_path / "state"),
        ],
        env={"OPENCODE_API_KEY": "k"},
        input="y\ntry again\n",
    )
    assert result.exit_code == 0, result.output
    assert "Cancelled current turn. Session kept." in result.output
    assert "recovered" in result.output
