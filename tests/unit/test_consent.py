import json
import shutil
import sqlite3
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest
from fake_provider import FakeProvider, call_delta, fake_provider
from test_cli import FakeContainerSandbox
from test_tui import _idle, _until
from textual.widgets import Button, Static
from typer.testing import CliRunner, Result

import latch.cli as cli
import latch.consent as consent_module
from latch.config import (
    DEFAULT_BASE_URL,
    DEFAULT_USAGE_URL,
    ConfigError,
    Settings,
    load_settings,
    usage_url_for,
)
from latch.consent import consent_for, describe_consent, load_consents, save_consent
from latch.interactive import TurnClient
from latch.sandbox.local import LocalSandbox
from latch_tui.app import LatchApp, MessageBox
from latch_tui.dialogs import ConfirmFolder

ENV_PASSWORD = "Made-Up_pass.9931"
TOKEN = "ghp_" + "a1B2c3D4e5" * 4
API_KEY = "made-up-api-key-5512"


class TuiSandbox(LocalSandbox):
    async def start(self) -> None:
        return None


@pytest.fixture
def provider() -> Iterator[FakeProvider]:
    with fake_provider() as running:
        yield running


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: FakeProvider) -> Path:
    monkeypatch.setattr(cli, "ContainerSandbox", FakeContainerSandbox)
    monkeypatch.setenv("OPENCODE_API_KEY", API_KEY)
    monkeypatch.setenv("LATCH_BASE_URL", provider.url)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    folder = tmp_path / "repo"
    folder.mkdir()
    (folder / ".env").write_text(f"DB_PASSWORD={ENV_PASSWORD}\n", encoding="utf-8")
    (folder / "app.py").write_text(
        f'password = "{ENV_PASSWORD}"\ntoken = "{TOKEN}"\n', encoding="utf-8"
    )
    return folder


def _state(source: Path) -> Path:
    return source.parent / "state"


def _cli(source: Path, *args: str, answers: str = "") -> Result:
    return CliRunner().invoke(
        cli.app, [*args, "--state-dir", str(_state(source))], input=answers
    )


def _run(source: Path, answers: str = "", *args: str) -> Result:
    return _cli(source, "run", "go", "-C", str(source), *args, answers=answers)


def _session(source: Path) -> str:
    with sqlite3.connect(_state(source) / "latch.db") as conn:
        return str(conn.execute("SELECT session_id FROM events").fetchone()[0])


def _unfinished(source: Path, provider: FakeProvider) -> str:
    """Stop a run at its step limit, so that it can be resumed."""
    provider.deltas = [call_delta("read_file", {"path": "app.py"})]
    result = _run(source, "y\n", "--max-steps", "1")
    assert result.exit_code == 1, result.output
    provider.requests.clear()
    return _session(source)


def _allow_more_steps(source: Path) -> None:
    with sqlite3.connect(_state(source) / "latch.db") as conn:
        conn.execute(
            "UPDATE events SET payload = json_set(payload, '$.config.max_steps', 5) WHERE seq = 1"
        )


def _app(source: Path, base_url: str) -> LatchApp:
    def make_client(settings: Settings) -> TurnClient:
        return cli._make_client(settings)

    return LatchApp(
        source=source,
        state_dir=_state(source),
        settings=Settings(base_url=base_url),
        saved_rules=[],
        make_sandbox=lambda paths, settings: TuiSandbox(paths.workspace),
        make_client=make_client,
    )


@pytest.mark.parametrize("answers", ["n\n", ""])
@pytest.mark.parametrize("command", ["run", "chat"])
def test_nothing_is_sent_or_stored_without_consent(
    source: Path, provider: FakeProvider, command: str, answers: str
) -> None:
    result = _cli(source, command, "go", "-C", str(source), answers=answers)
    assert result.exit_code == 1
    assert "Nothing was sent." in result.output
    assert provider.requests == []
    assert not _state(source).exists()

    agreed = _cli(source, command, "go", "-C", str(source), answers="y\n")
    assert agreed.exit_code == 0, agreed.output
    assert len(provider.requests) == 1


async def test_the_terminal_app_sends_nothing_without_consent(
    source: Path, provider: FakeProvider
) -> None:
    app = _app(source, provider.url)
    async with app.run_test(size=(120, 40)) as pilot:
        for answer, sent in (("n", 0), ("y", 1)):
            box = app.query_one(MessageBox)
            box.focus()
            box.text = "hello"
            await pilot.press("enter")
            await _until(pilot, lambda: isinstance(app.screen, ConfirmFolder))
            shown = "\n".join(str(item.render()) for item in app.screen.query(Static))
            assert provider.url in shown
            assert "contents of files the agent reads" in shown
            assert provider.requests == []
            await pilot.press(answer)
            await _until(pilot, lambda: _idle(app))
            assert len(provider.requests) == sent


async def test_the_prompt_buttons_stay_visible_on_a_small_screen(source: Path) -> None:
    for number in range(5):
        address = f"https://models-{number}.example/v1"
        save_consent(consent_for(source, address), _state(source))
    app = _app(source, "http://models.example/v1")
    async with app.run_test(size=(80, 24)) as pilot:
        app.query_one(MessageBox).text = "hello"
        await pilot.press("enter")
        await _until(pilot, lambda: isinstance(app.screen, ConfirmFolder))
        await pilot.pause()
        for button in app.screen.query(Button):
            assert button.region.height > 0
            assert app.screen.region.contains_region(button.region)


def test_the_prompt_names_the_folder_the_address_and_the_data(
    source: Path, provider: FakeProvider
) -> None:
    shown = _run(source, "n\n").output
    assert str(source) in shown
    assert provider.url in shown
    assert "contents of files the agent reads" in shown
    assert "output of commands" in shown
    assert "API key" in shown
    assert "not encrypted" not in shown


def test_consent_is_asked_once_and_again_for_another_address(
    source: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run(source, "y\n").exit_code == 0
    again = _run(source)
    assert again.exit_code == 0, again.output
    assert "agreement" not in again.output
    provider.requests.clear()
    with fake_provider() as other:
        monkeypatch.setenv("LATCH_BASE_URL", other.url)
        moved = _run(source, "n\n")
        assert moved.exit_code == 1
        assert f"you agreed before to: {provider.url}" in moved.output
        assert other.requests == provider.requests == []


def test_consent_is_asked_again_when_the_data_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_consent(consent_for(tmp_path, DEFAULT_BASE_URL), tmp_path)
    assert consent_for(tmp_path, f"{DEFAULT_BASE_URL}/") in load_consents(tmp_path)
    monkeypatch.setattr(consent_module, "DATA_SENT", "more")
    newer = consent_module.Consent(str(tmp_path), (DEFAULT_BASE_URL, DEFAULT_USAGE_URL), "more")
    assert newer not in load_consents(tmp_path)


def test_an_older_consent_asks_again(source: Path, provider: FakeProvider) -> None:
    _state(source).mkdir()
    (_state(source) / "confirmed_directories.json").write_text(json.dumps([str(source)]))
    assert _run(source).exit_code == 1
    assert provider.requests == []


@pytest.mark.parametrize("damage", ["", "{", "{}", "[1]", '[{"source": "x"}]'])
def test_a_damaged_consent_file_asks_again(tmp_path: Path, damage: str) -> None:
    (tmp_path / "consents.json").write_text(damage)
    assert load_consents(tmp_path) == []
    save_consent(consent_for(tmp_path, DEFAULT_BASE_URL), tmp_path)
    assert len(load_consents(tmp_path)) == 1


def test_an_unencrypted_address_has_a_warning(tmp_path: Path) -> None:
    def shown(url: str) -> str:
        return describe_consent(consent_for(tmp_path, url), tmp_path)

    assert "not encrypted" in shown("http://models.example/v1")
    assert "not encrypted" not in shown("https://models.example/v1")
    assert "not encrypted" not in shown("http://localhost:8080/v1")


def test_resume_uses_the_saved_address(source: Path, provider: FakeProvider) -> None:
    session_id = _unfinished(source, provider)
    _allow_more_steps(source)
    result = _cli(source, "resume", session_id)
    assert result.exit_code == 0, result.output
    assert "agreement" not in result.output
    assert [request["key"] for request in provider.requests] == [f"Bearer {API_KEY}"]


def test_resume_stops_when_the_address_changed(
    source: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _unfinished(source, provider)
    _allow_more_steps(source)
    with fake_provider() as other:
        monkeypatch.setenv("LATCH_BASE_URL", other.url)
        for answers in ("", "n\n"):
            stopped = _cli(source, "resume", session_id, answers=answers)
            assert stopped.exit_code == 1
            assert provider.url in stopped.output and other.url in stopped.output
            assert provider.requests == []
        agreed = _cli(source, "resume", session_id, answers="y\n")
        assert agreed.exit_code == 0, agreed.output
        assert len(provider.requests) == 1
        assert other.requests == []


@pytest.mark.parametrize("missing", ["folder", "record"])
def test_resume_asks_when_the_folder_is_missing_or_unknown(
    source: Path, provider: FakeProvider, missing: str
) -> None:
    session_id = _unfinished(source, provider)
    _allow_more_steps(source)
    if missing == "folder":
        (_state(source) / "consents.json").unlink()
        shutil.rmtree(source)
    else:
        with sqlite3.connect(_state(source) / "latch.db") as conn:
            conn.execute(
                "UPDATE events SET payload = json_remove(payload, '$.config.source_dir') "
                "WHERE seq = 1"
            )
    stopped = _cli(source, "resume", session_id)
    assert stopped.exit_code == 1
    assert "Nothing was sent." in stopped.output
    assert provider.requests == []
    assert _cli(source, "resume", session_id, answers="y\n").exit_code == 0
    assert len(provider.requests) == 1


def test_resume_of_an_unknown_session_creates_nothing(source: Path) -> None:
    assert _cli(source, "resume", "nothing").exit_code == 1
    assert not _state(source).exists()


def test_the_usage_check_goes_only_to_the_default_provider() -> None:
    assert usage_url_for(DEFAULT_BASE_URL) == DEFAULT_USAGE_URL
    assert usage_url_for(f"{DEFAULT_BASE_URL}/") == DEFAULT_USAGE_URL
    assert usage_url_for("https://models.example/v1") == ""


@pytest.mark.parametrize(
    "address", ["models.example", "ftp://models.example", "https://", "https://me:pw@models.example"]
)
def test_an_unusable_address_is_refused(tmp_path: Path, address: str) -> None:
    with pytest.raises(ConfigError) as error:
        load_settings(tmp_path / "none.toml", {"LATCH_BASE_URL": address})
    assert "pw" not in str(error.value)


@pytest.mark.parametrize("command", ["run", "chat"])
def test_secrets_stay_out_of_requests_logs_traces_and_exports(
    source: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    exported: list[str] = []
    monkeypatch.setattr(
        cli,
        "export_trace_in_background",
        lambda events: exported.extend(event.model_dump_json() for event in events),
    )
    long_output = "cat app.py; printenv OPENCODE_API_KEY; seq 1 20000; cat app.py"
    provider.deltas = [
        call_delta("read_file", {"path": "app.py"}),
        call_delta("bash", {"command": long_output}),
        call_delta("grep", {"pattern": "find"}),
    ]
    (source / "long.txt").write_text("find " + "x " * 135 + TOKEN)
    monkeypatch.setattr(
        cli, "_chat_policy", lambda state, console: cli.PermissionPolicy.headless()
    )
    message = f"use {ENV_PASSWORD} and {API_KEY}"
    result = _cli(source, command, message, "-C", str(source), answers="y\n")
    assert result.exit_code == 0, result.output
    assert len(provider.requests) >= 4
    trace = _cli(source, "trace", _session(source))
    assert trace.exit_code == 0
    session = _state(source) / "sessions" / _session(source)
    artifacts = [path.read_text() for path in (session / "artifacts").iterdir()]
    assert artifacts
    places = {
        "requests": "".join(request["body"] for request in provider.requests),
        "log": "".join(
            path.read_bytes().decode("latin-1") for path in _state(source).glob("latch.db*")
        ),
        "artifacts": "".join(artifacts),
        "trace": trace.output,
        "exports": "".join(exported),
    }
    for place, text in places.items():
        assert text, place
        for secret in (ENV_PASSWORD, TOKEN[:12], API_KEY):
            assert secret not in text, place
        if place != "trace":
            assert "[hidden by Latch]" in text, place


def test_secrets_that_the_model_writes_stay_out_of_the_log(
    source: Path, provider: FakeProvider
) -> None:
    provider.deltas = [
        call_delta("bash", {"command": f"echo {TOKEN}"}),
        {"content": f"I used {ENV_PASSWORD}"},
    ]
    assert _run(source, "y\n").exit_code == 0
    with sqlite3.connect(_state(source) / "latch.db") as conn:
        log = "".join(row[0] for row in conn.execute("SELECT payload FROM events"))
    assert "I used [hidden by Latch]" in log
    assert "echo [hidden by Latch]" in log
    assert TOKEN not in log and ENV_PASSWORD not in log


def test_older_logs_are_hidden_when_resumed_traced_and_exported(
    source: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    exported: list[str] = []
    monkeypatch.setattr(
        cli,
        "export_trace_in_background",
        lambda events: exported.extend(event.model_dump_json() for event in events),
    )
    session_id = _unfinished(source, provider)
    _allow_more_steps(source)
    with sqlite3.connect(_state(source) / "latch.db") as conn:
        conn.execute(
            "UPDATE events SET payload = replace(payload, '[hidden by Latch]', ?)", (TOKEN,)
        )
        kept = "".join(row[0] for row in conn.execute("SELECT payload FROM events"))
        assert TOKEN in kept
    assert _cli(source, "resume", session_id).exit_code == 0
    assert TOKEN not in provider.requests[0]["body"]
    assert TOKEN not in _cli(source, "trace", session_id).output
    assert "[hidden by Latch]" in "".join(exported)
    assert TOKEN not in "".join(exported)


def test_state_files_are_private(source: Path, provider: FakeProvider) -> None:
    del provider
    state = _state(source)
    state.mkdir(mode=0o700)
    (state / "latch.db").touch(mode=0o644)
    (state / "sessions").mkdir(mode=0o755)
    assert _run(source, "y\n").exit_code == 0
    session = state / "sessions" / _session(source)
    for folder in (state, state / "sessions", session):
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    for file in (state / "latch.db", state / "consents.json"):
        assert stat.S_IMODE(file.stat().st_mode) == 0o600
