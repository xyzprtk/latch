import json
import os
import time
from pathlib import Path

import pytest

from latch.models.openai_chat import OpenAIChatClient
from latch.sandbox.local import LocalSandbox
from latch.secrets import HIDDEN, Redactor, read_secret_values, secret_values
from latch.tools.base import SessionToolState, ToolContext
from latch.tools.files import EditFileTool, WriteFileTool

KEY_BODY = "MIIEmadeUpKeyBody+/=\n" * 3


@pytest.mark.parametrize(
    "secret",
    [
        "AKIA" + "Q" * 16,
        "ghp_" + "a1" * 18,
        "github_pat_" + "a1_" * 20,
        "glpat-" + "a1" * 10,
        "xoxb-" + "1234567890-ab",
        "AIza" + "b" * 35,
        "npm_" + "c3" * 18,
        "pypi-" + "d4" * 30,
        "sk_live_" + "e5" * 10,
        "sk-proj-" + "f6" * 12,
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NSJ9.c2lnbmF0dXJl",
        f"-----BEGIN RSA PRIVATE KEY-----\n{KEY_BODY}-----END RSA PRIVATE KEY-----",
        f"-----BEGIN PRIVATE KEY-----\n{KEY_BODY}",
    ],
)
def test_known_formats_are_hidden(secret: str) -> None:
    assert Redactor()(f'x = "{secret}"; y') == f'x = "{HIDDEN}"; y'


@pytest.mark.parametrize(
    "text",
    [
        "task-list-of-things-to-do-1234",
        "sk-learn-based-pipeline-helper",
        "assert header == '-----BEGIN CERTIFICATE-----'",
        "commit 18d3fcf0a9b8c7d6e5f4a3b2c1d0e9f8a7b6c5d4",
        "def test_key_is_read(token): ...",
    ],
)
def test_ordinary_text_stays(text: str) -> None:
    assert Redactor()(text) == text


def test_a_key_header_in_code_does_not_hide_the_rest() -> None:
    code = 'HEADER = "-----BEGIN PRIVATE KEY-----"\nprint("still here")\n'
    assert 'print("still here")' in Redactor()(code)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("DB_PASSWORD=Made-Up.77x", {"Made-Up.77x"}),
        ("export API_TOKEN='two words 12'", {"two words 12"}),
        ('{"client_secret": "json-Value-1"}', {"json-Value-1"}),
        ("api_key: yaml-Value-1\n", {"yaml-Value-1"}),
        ("machine x login me password netrc-Value1", {"netrc-Value1"}),
        ("DATABASE_URL=postgres://me:url-Pass-1@db/x", {"url-Pass-1"}),
        ("//registry.npmjs.org/:_authToken=npmrc-Value-1", {"npmrc-Value-1"}),
        ("PASSWORD=development", set()),
        ("API_KEY=${REAL_KEY}", set()),
        ("API_KEY=<your-key-here>", set()),
        ("SSL_KEY_FILE=certs/server.pem", set()),
        ("AUTH_URL=http://localhost:8000", set()),
        ("HOST=Some-Value-123", set()),
        ("# the key configuration.", set()),
    ],
)
def test_values_are_found_by_their_name(text: str, expected: set[str]) -> None:
    assert set(secret_values(text)) == expected


def test_values_are_hidden_also_inside_json() -> None:
    hide = Redactor(['quote"and\\slash', "short"])
    assert hide('quote"and\\slash') == HIDDEN
    assert hide(json.dumps({"x": 'quote"and\\slash'})) == json.dumps({"x": HIDDEN})
    assert hide("short") == "short"


def test_the_longest_value_is_hidden_first() -> None:
    assert Redactor(["Value-123", "Value-123-longer"])("Value-123-longer") == HIDDEN


def test_only_ordinary_files_are_read(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.write_text("TOKEN=outside-Value-1")
    source = tmp_path / "repo"
    (source / ".aws").mkdir(parents=True)
    (source / ".aws" / "credentials").write_text("aws_secret_access_key = folder-Value-1")
    (source / ".aws" / "link").symlink_to(outside)
    (source / ".env").symlink_to(outside)
    os.mkfifo(source / "secrets")
    (source / "big.key").write_text("TOKEN=large-Value-1\n" + "x" * 1_000_001)
    names = [".aws", ".env", "secrets", "big.key", "gone"]
    assert read_secret_values(source, names) == {"folder-Value-1"}


def test_hiding_is_fast_on_large_text() -> None:
    texts = ["key" * 100_000, "-----BEGIN PRIVATE KEY-----" * 2_000, "eyJ" * 100_000, "a" * 300_000]
    start = time.perf_counter()
    for text in texts:
        Redactor(["Value-123"])(text)
        list(secret_values(text))
    assert time.perf_counter() - start < 20


async def test_a_hidden_value_is_never_written_to_a_file(tmp_path: Path) -> None:
    file = tmp_path / "app.py"
    file.write_text('token = "real"\n')
    context = ToolContext(sandbox=LocalSandbox(tmp_path), session_id="s", state=SessionToolState())
    write, edit = WriteFileTool(), EditFileTool()
    for tool, arguments in (
        (write, {"path": "app.py", "content": f'token = "{HIDDEN}"\n'}),
        (edit, {"path": "app.py", "old_text": "token", "new_text": HIDDEN}),
        (edit, {"path": "app.py", "old_text": HIDDEN, "new_text": "x"}),
    ):
        result = await tool.run(tool.input_model(**arguments), context)
        assert result.is_error
        assert "stands for a secret" in result.content
    assert file.read_text() == 'token = "real"\n'


def test_the_api_key_is_hidden_in_provider_errors() -> None:
    client = OpenAIChatClient(api_key="key-123", base_url="http://x", usage_url="")
    assert "key-123" not in str(client._stream_error({"message": "bad key key-123"}))
    empty = OpenAIChatClient(api_key="", base_url="http://x", usage_url="")
    assert str(empty._stream_error("bad")) == "Provider stream error: bad"
