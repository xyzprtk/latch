import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

import latch.cli as cli
from latch.models.scripted import ScriptedModel, ScriptedReply


class FakeClient:
    replies: list[object] = []
    kwargs_seen: list[dict[str, object]] = []

    def __init__(self, **kwargs: object) -> None:
        type(self).kwargs_seen.append(kwargs)
        self._inner = ScriptedModel(list(type(self).replies))

    def complete(self, request):  # type: ignore[no-untyped-def]
        return self._inner.complete(request)

    async def aclose(self) -> None:
        return None


def test_cli_runs_and_writes_session_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeClient.replies = [ScriptedReply(text="Hello from Latch")]
    FakeClient.kwargs_seen = []
    monkeypatch.setattr(cli, "OpenAIChatClient", FakeClient)
    monkeypatch.chdir(tmp_path)

    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        ["run", "say hello", "--max-steps", "3"],
        env={"OPENCODE_API_KEY": "test-key"},
    )
    assert result.exit_code == 0, result.output
    assert "Hello from Latch" in result.output
    db = tmp_path / ".latch" / "latch.db"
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


def test_cli_missing_api_key_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    result = runner.invoke(cli.app, ["run", "hi"], env={"OPENCODE_API_KEY": ""})
    assert result.exit_code == 1
    assert "OPENCODE_API_KEY" in result.output


def test_cli_non_completed_run_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from latch.models.base import ProviderError

    FakeClient.replies = [ProviderError("bad request", status_code=400)]
    monkeypatch.setattr(cli, "OpenAIChatClient", FakeClient)
    monkeypatch.chdir(tmp_path)

    runner = CliRunner()
    result = runner.invoke(cli.app, ["run", "hi"], env={"OPENCODE_API_KEY": "test-key"})
    assert result.exit_code == 1
    assert "Run stopped: model_error" in result.output
