import json
import os
import time
from pathlib import Path

import httpx
import pytest

from latch.models.base import ModelError, ModelRequest
from latch.models.openai_chat import OpenAIChatClient
from latch.sandbox.base import ExecResult
from latch.sandbox.local import LocalSandbox
from latch.secrets import HIDDEN, Redactor, read_secret_values, secret_values
from latch.tools.base import SessionToolState, ToolContext
from latch.tools.files import EditFileTool, WriteFileTool
from latch.tools.search import GrepInput, GrepTool
from latch.tools.testing import RunTestsInput, RunTestsTool

KEY_BODY = ("MIIEmadeUpKeyBody+/A" * 3 + "abcd\n") * 3 + "lastLine12==\n"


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
        "sk-proj-" + "F6" * 12,
        "sk-" + "f6" * 16,
        "sk-or-v1-" + "f6" * 32,
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NSJ9.c2lnbmF0dXJl",
        f"-----BEGIN RSA PRIVATE KEY-----\n{KEY_BODY}-----END RSA PRIVATE KEY-----",
        f"-----BEGIN PGP PRIVATE KEY BLOCK-----\nVersion: GnuPG v2\n\n{KEY_BODY}=aB3d\n"
        "-----END PGP PRIVATE KEY BLOCK-----",
        "-----BEGIN EC PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,A1B2\n\n"
        f"{KEY_BODY}-----END EC PRIVATE KEY-----",
        f"-----BEGIN PRIVATE KEY-----\n{KEY_BODY}-----END PRIVATE KEY-----".replace("\n", "\\n"),
    ],
)
def test_known_formats_are_hidden(secret: str) -> None:
    assert Redactor()(f'x = "{secret}"; y') == f'x = "{HIDDEN}"; y'


@pytest.mark.parametrize(
    "text",
    [
        "task-list-of-things-to-do-1234",
        "sk-learn-based-pipeline-helper",
        "MARKERS = ('-----BEGIN PRIVATE KEY-----', '-----END PRIVATE KEY-----')",
        "sk-learn-model-selection-v2-utils",
        "assert header == '-----BEGIN CERTIFICATE-----'",
        "commit 18d3fcf0a9b8c7d6e5f4a3b2c1d0e9f8a7b6c5d4",
        "def test_key_is_read(token): ...",
    ],
)
def test_ordinary_text_stays(text: str) -> None:
    assert Redactor()(text) == text


@pytest.mark.parametrize("numbered", [False, True])
def test_a_key_without_its_end_is_hidden(numbered: bool) -> None:
    lines = f"-----BEGIN PRIVATE KEY-----\n{KEY_BODY}".splitlines()[:-1]
    text = "\n".join(f"{n:>5}  {line}" for n, line in enumerate(lines, 1) if numbered or line)
    assert "MIIE" not in Redactor()(text)


@pytest.mark.parametrize(
    "line",
    [
        "# " + "=" * 70,
        "/" * 70,
        "SHA = '18d3fcf0a9b8c7d6e5f4a3b2c1d0e9f8a7b6c5d4'",
        "path = 'src/some/very/long/path/to/a/folder/with/many/parts/inside'",
    ],
)
def test_ordinary_lines_after_a_key_marker_stay(line: str) -> None:
    code = f'BEGIN = "-----BEGIN PRIVATE KEY-----"\n{line}\nEND = "-----END PRIVATE KEY-----"\n'
    assert Redactor()(code) == code


@pytest.mark.parametrize("ended", [True, False])
@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("tests/test-tls 2.py:{}: ", ""),
        ("test_tls.py-{}-", ""),
        ("tests/tls-1-2/keys.py:{}: ", ""),
        ("certs-2024-01/my keys.py-{}-", ""),
        ("my tests/keys.py:", ""),
        ("key += '", "'"),
        ("<line>", "</line>"),
        ("test_tls.py:", ""),
        ('    b"', '\\n"'),
        ("test_tls.py:{}:     '", "\\n'"),
    ],
)
def test_a_key_is_hidden_when_each_line_has_a_prefix(
    before: str, after: str, ended: bool
) -> None:
    headers = "Proc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,A1B2\n" + "Comment: made up\n" * 3
    for header in ("", f"{headers}\n"):
        key = f"-----BEGIN PRIVATE KEY-----\n{header}{KEY_BODY}-----END PRIVATE KEY-----"
        lines = key.splitlines() if ended else key.splitlines()[:-2]
        text = "\n".join(before.format(n) + line + after for n, line in enumerate(lines, 1))
        hidden = Redactor()(f"{text}\nnext = 1")
        assert "MIIE" not in hidden
        assert hidden.endswith("next = 1")
        assert ("lastLine" not in hidden) or not ended


def test_key_data_far_from_a_marker_is_not_part_of_the_key() -> None:
    code = "-----BEGIN PRIVATE KEY-----\n" + "x = 1\n" * 9 + KEY_BODY
    assert Redactor()(code) == code


def test_only_the_key_itself_is_hidden() -> None:
    marker = "-----BEGIN PRIVATE KEY-----"
    key = f"{marker}\n{KEY_BODY}-----END PRIVATE KEY-----"
    assert Redactor()(f"B = '{marker}'\n{key}") == f"B = '{marker}'\n{HIDDEN}"
    first_lines = "\n".join(key.splitlines()[:3] + ["next = 1"])
    assert Redactor()(json.dumps(first_lines)) == f'"{HIDDEN}\\nnext = 1"'


def test_key_markers_in_code_hide_nothing() -> None:
    code = (
        'BEGIN = "-----BEGIN PRIVATE KEY-----"\n\n\ndef strip(text):\n'
        '    return text.replace(BEGIN, "").replace(END, "")\n\n\n'
        'END = "-----END PRIVATE KEY-----"\n'
    )
    assert Redactor()(code) == code


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("DB_PASSWORD=Made-Up.77x", {"Made-Up.77x"}),
        ("export API_TOKEN='two words 12'", {"two words 12"}),
        ('{"client_secret": "json-Value-1"}', {"json-Value-1"}),
        ("api_key: yaml-Value-1\n", {"yaml-Value-1"}),
        ("DB_PASS=Value-1234\nSMTP_PW = Value-5678 # old", {"Value-1234", "Value-5678"}),
        ("PASSWORD=correct horse Battery 9", {"correct horse Battery 9"}),
        ("#OLD_TOKEN=Value-1234", {"Value-1234"}),
        ("DB_PASSWORD2=Value-1234\npassword1 : Value-5678", {"Value-1234", "Value-5678"}),
        ("environment:\n  - DB_PASSWORD=Value-1234", {"Value-1234"}),
        (r'{"password": "a\"Value-1"}', {r'a\"Value-1', 'a"Value-1'}),
        ("PASSWORD=Configuration", set()),
        ('{"auths": {"r": {"auth": "dXNlcjpwYXNz"}}}', {"dXNlcjpwYXNz"}),
        ("clientSecret: 'camel-Value-1'", {"camel-Value-1"}),
        ("DATABASE_URL=postgres://me:url-Pass-1@db/x", {"url-Pass-1"}),
        ("//registry.npmjs.org/:_authToken=npmrc-Value-1", {"npmrc-Value-1"}),
        ("PASSWORD=development", set()),
        ("API_KEY=${REAL_KEY}", set()),
        ("API_KEY=<your-key-here>", set()),
        ("SSL_KEY_FILE=certs/server.pem", set()),
        ("AUTH_URL=http://localhost:8000", set()),
        ("HOST=Some-Value-123", set()),
        ("# the key configuration.", set()),
        ("# Set the token Authorization header\n# password Required", set()),
        ("AUTH_USER_MODEL=accounts.CustomUser", set()),
        ("SECRET_BACKEND=django.contrib.auth.backends.ModelBackend", set()),
        ("TOKEN_URL=/api/v1/token\nTOKEN_PATH=/api/v1/token\nTOKEN=/api/v1/token", set()),
        ("KEYBOARD=us-international", set()),
        ("TOKEN_LIFETIME=86400000", set()),
        ("PUBLIC_KEY=Value-1234", set()),
    ],
)
def test_values_are_found_by_their_name(text: str, expected: set[str]) -> None:
    assert set(secret_values(text)) == expected


@pytest.mark.parametrize(
    ("name", "text"),
    [
        (".netrc", "machine x login me password made-Up-Value1"),
        (".pgpass", "localhost:5432:db:me:made-Up-Value1\n"),
        (".htpasswd", "me:made-Up-Value1\n"),
        (".git-credentials", "https://me:made-Up-Value1@code.example\n"),
    ],
)
def test_password_files_have_their_own_layout(tmp_path: Path, name: str, text: str) -> None:
    (tmp_path / name).write_text(text)
    assert read_secret_values(tmp_path, [name]) == {"made-Up-Value1"}


@pytest.mark.parametrize("marker", ["pyvenv.cfg", "conda-meta"])
def test_an_environment_folder_named_env_is_not_read(tmp_path: Path, marker: str) -> None:
    (tmp_path / ".env" / "lib").mkdir(parents=True)
    (tmp_path / ".env" / "lib" / "settings.txt").write_text("key = some.Value-1234")
    assert read_secret_values(tmp_path, [".env"]) == {"some.Value-1234"}
    (tmp_path / ".env" / marker).touch()
    assert read_secret_values(tmp_path, [".env"]) == set()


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
    (source / ".aws" / "helper.py").write_text("token = 'source-Value-1'")
    names = [".aws", ".env", "secrets", "big.key", "gone"]
    assert read_secret_values(source, names) == {"folder-Value-1"}


def test_hiding_is_fast_on_large_text() -> None:
    texts = [
        *("key" * 100_000, "key=" * 75_000, "key:" * 75_000, "a://" * 75_000, "eyJ" * 100_000),
        *("-----BEGIN PRIVATE KEY-----" * 10_000, "a" * 300_000, "sk-" + "a" * 300_000),
        "-----BEGIN PRIVATE KEY-----" + ("a" * 39 + "\n") * 7_000,
        "-----BEGIN PRIVATE KEY-----" + ("a" * 64 + "\n") * 4_000,
        ("-----BEGIN PRIVATE KEY-----" + "\n1:1:" * 60) * 800,
        ("-----BEGIN PRIVATE KEY-----\n" + "- " * 3_990 + "x y\n") * 60,
    ]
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


async def test_cut_text_leaves_no_part_of_a_secret(tmp_path: Path) -> None:
    token = "ghp_" + "a1" * 20
    (tmp_path / "long.txt").write_text("find " + "x " * 135 + token + " y" * 300)
    context = ToolContext(
        sandbox=LocalSandbox(tmp_path), session_id="s", state=SessionToolState(), hide=Redactor()
    )
    found = await GrepTool().run(GrepInput(pattern="find"), context)
    assert found.content.startswith("long.txt:1: find x x")
    assert len(found.content) == len("long.txt:1: ") + 300
    assert HIDDEN in found.content
    assert "ghp_" not in found.content


async def test_failure_details_are_hidden_before_they_are_cut(tmp_path: Path) -> None:
    trace = "x " * 590 + "ghp_" + "a1" * 20
    report = f'<r><testcase name="t"><failure message="m">{trace}</failure></testcase></r>'

    class ReportSandbox(LocalSandbox):
        async def exec(self, command: str, timeout_s: float) -> ExecResult:
            del timeout_s
            return ExecResult(0, report if command.startswith("cat ") else "", "")

    context = ToolContext(
        sandbox=ReportSandbox(tmp_path),
        session_id="s",
        state=SessionToolState(),
        hide=Redactor(),
    )
    result = await RunTestsTool().run(RunTestsInput(), context)
    assert "x x x" in result.content
    assert "ghp_" not in result.content


async def test_the_api_key_is_hidden_in_rejected_requests() -> None:
    def reject(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"bad {request.headers['Authorization']}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(reject)) as http:
        client = OpenAIChatClient(
            api_key="key-123", base_url="http://x", usage_url="", http_client=http
        )
        with pytest.raises(ModelError) as error:
            async for _ in client.complete(ModelRequest(model="m", messages=[], tools=[])):
                pass
    assert HIDDEN in str(error.value)
    assert "key-123" not in str(error.value)


def test_the_api_key_is_hidden_in_provider_errors() -> None:
    client = OpenAIChatClient(api_key="key-123", base_url="http://x", usage_url="")
    assert "key-123" not in str(client._stream_error({"message": "bad key key-123"}))
    empty = OpenAIChatClient(api_key="", base_url="http://x", usage_url="")
    assert str(empty._stream_error("bad")) == "Provider stream error: bad"
