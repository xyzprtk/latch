import asyncio
import tempfile
from pathlib import Path

from hypothesis import assume, given
from hypothesis import strategies as st

from latch.sandbox.local import LocalSandbox
from latch.tools.base import SessionToolState, ToolContext
from latch.tools.files import (
    EditFileInput,
    EditFileTool,
    ReadFileInput,
    ReadFileTool,
    WriteFileInput,
    WriteFileTool,
)


def _context(tmp_path: Path, files: dict[str, bytes] | None = None) -> ToolContext:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    for relative, data in (files or {}).items():
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return ToolContext(
        session_id="s1",
        sandbox=LocalSandbox(workspace),
        state=SessionToolState(),
    )


async def test_read_file_numbers_lines_and_pages(tmp_path: Path) -> None:
    ctx = _context(tmp_path, {"a.py": b"one\ntwo\nthree\n"})
    tool = ReadFileTool()
    result = await tool.run(ReadFileInput(path="a.py"), ctx)
    assert "1  one" in result.content
    assert "3  three" in result.content
    assert "3 lines" in result.content
    assert result.is_error is False
    assert "a.py" in ctx.state.read_hashes

    paged = await tool.run(ReadFileInput(path="a.py", start_line=2, end_line=2), ctx)
    assert "2  two" in paged.content
    assert "1  one" not in paged.content
    assert "[Showing lines 2-2 of 3." in paged.content


async def test_read_file_caps_large_pages_and_refuses_binary(tmp_path: Path) -> None:
    lines = "".join(f"line {number}\n" for number in range(1, 251)).encode()
    ctx = _context(tmp_path, {"big.txt": lines, "blob.bin": b"\x00\x01\x02"})
    tool = ReadFileTool()
    result = await tool.run(ReadFileInput(path="big.txt"), ctx)
    assert "250 lines" in result.content
    assert "line 200" in result.content
    assert "line 201" not in result.content
    assert "Use start_line and end_line" in result.content

    binary = await tool.run(ReadFileInput(path="blob.bin"), ctx)
    assert binary.is_error is True
    assert "Binary file" in binary.content
    assert "3 bytes" in binary.content


async def test_missing_file_and_path_escape_are_errors(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    tool = ReadFileTool()
    missing = await tool.run(ReadFileInput(path="missing.txt"), ctx)
    assert missing.is_error is True
    escaped = await tool.run(ReadFileInput(path="../outside.txt"), ctx)
    assert escaped.is_error is True
    assert "escapes" in escaped.content


async def test_edit_requires_read_unique_match_and_fresh_hash(tmp_path: Path) -> None:
    ctx = _context(tmp_path, {"a.py": b"value = 1\nvalue = 1\n"})
    read_tool = ReadFileTool()
    edit_tool = EditFileTool()
    edit = EditFileInput(path="a.py", old_text="value = 1", new_text="value = 2")

    unread = await edit_tool.run(edit, ctx)
    assert unread.is_error is True
    assert "has not been read" in unread.content

    await read_tool.run(ReadFileInput(path="a.py"), ctx)
    ambiguous = await edit_tool.run(edit, ctx)
    assert ambiguous.is_error is True
    assert "2 times" in ambiguous.content

    await read_tool.run(ReadFileInput(path="a.py"), ctx)
    missing = await edit_tool.run(
        EditFileInput(path="a.py", old_text="nope", new_text="x"), ctx
    )
    assert missing.is_error is True
    assert "not found" in missing.content

    assert (ctx.sandbox.workspace / "a.py").read_bytes() == b"value = 1\nvalue = 1\n"
    (ctx.sandbox.workspace / "a.py").write_bytes(b"changed elsewhere\n")
    stale = await edit_tool.run(edit, ctx)
    assert stale.is_error is True
    assert "changed since it was last read" in stale.content


async def test_edit_reports_near_match_with_different_whitespace(tmp_path: Path) -> None:
    ctx = _context(tmp_path, {"a.py": b"value = 1\n"})
    await ReadFileTool().run(ReadFileInput(path="a.py"), ctx)
    result = await EditFileTool().run(
        EditFileInput(path="a.py", old_text="value  =   1", new_text="value = 2"),
        ctx,
    )
    assert result.is_error is True
    assert "near match exists with different whitespace" in result.content


async def test_edit_multiline_crlf_old_text_with_lf(tmp_path: Path) -> None:
    ctx = _context(tmp_path, {"win.txt": b"one\r\ntwo\r\nthree\r\n"})
    await ReadFileTool().run(ReadFileInput(path="win.txt"), ctx)
    result = await EditFileTool().run(
        EditFileInput(path="win.txt", old_text="one\ntwo", new_text="one\nchanged"),
        ctx,
    )
    assert result.is_error is False
    assert (ctx.sandbox.workspace / "win.txt").read_bytes() == (
        b"one\r\nchanged\r\nthree\r\n"
    )


async def test_edit_preserves_crlf_encoding_and_line_endings(tmp_path: Path) -> None:
    ctx = _context(tmp_path, {"win.txt": b"one\r\ntwo\r\n", "latin.txt": b"caf\xe9\r\n"})
    await ReadFileTool().run(ReadFileInput(path="win.txt"), ctx)
    await ReadFileTool().run(ReadFileInput(path="latin.txt"), ctx)

    await EditFileTool().run(
        EditFileInput(path="win.txt", old_text="two", new_text="three\nfour"),
        ctx,
    )
    assert (ctx.sandbox.workspace / "win.txt").read_bytes() == (
        b"one\r\nthree\r\nfour\r\n"
    )

    await EditFileTool().run(
        EditFileInput(path="latin.txt", old_text="café", new_text="cafe"),
        ctx,
    )
    assert (ctx.sandbox.workspace / "latin.txt").read_bytes() == b"cafe\r\n"


async def test_write_file_creates_replaces_and_preserves_encoding(tmp_path: Path) -> None:
    ctx = _context(tmp_path, {"existing.txt": b"old\r\nline\r\n"})
    write = WriteFileTool()
    created = await write.run(
        WriteFileInput(path="nested/new.txt", content="line"), ctx
    )
    assert created.is_error is False
    assert (ctx.sandbox.workspace / "nested" / "new.txt").read_bytes() == b"line"

    replaced = await write.run(
        WriteFileInput(path="existing.txt", content="new\ncontent\n"), ctx
    )
    assert replaced.is_error is False
    assert (ctx.sandbox.workspace / "existing.txt").read_bytes() == (
        b"new\r\ncontent\r\n"
    )


async def test_write_file_refuses_binary_replacement(tmp_path: Path) -> None:
    ctx = _context(tmp_path, {"blob.bin": b"\x00\x01"})
    result = await WriteFileTool().run(
        WriteFileInput(path="blob.bin", content="text"), ctx
    )
    assert result.is_error is True
    assert "Binary file" in result.content


def test_edit_then_reverse_restores_file_exactly(tmp_path: Path) -> None:
    lines_strategy = st.lists(
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 _-=+", min_size=1, max_size=12),
        unique=True,
        min_size=3,
        max_size=6,
    )

    async def scenario(lines: list[str], replacement: str, newline: str) -> None:
        assume(replacement not in lines)
        workspace = tmp_path / f"ws-{abs(hash((tuple(lines), replacement, newline)))}"
        if workspace.exists():
            workspace = Path(tempfile.mkdtemp(prefix="latch-property-"))
        sandbox = LocalSandbox(workspace)
        original = (newline.join(lines) + newline).encode("utf-8")
        await sandbox.write_file("file.txt", original)
        ctx = ToolContext(session_id="s", sandbox=sandbox, state=SessionToolState())
        await ReadFileTool().run(ReadFileInput(path="file.txt"), ctx)
        first = await EditFileTool().run(
            EditFileInput(path="file.txt", old_text=lines[0], new_text=replacement),
            ctx,
        )
        assert first.is_error is False
        await ReadFileTool().run(ReadFileInput(path="file.txt"), ctx)
        second = await EditFileTool().run(
            EditFileInput(path="file.txt", old_text=replacement, new_text=lines[0]),
            ctx,
        )
        assert second.is_error is False
        assert (workspace / "file.txt").read_bytes() == original

    @given(
        lines_strategy,
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyz0123456789 _-=+",
            min_size=1,
            max_size=12,
        ),
        st.sampled_from(["\n", "\r\n"]),
    )
    def property_test(lines: list[str], replacement: str, newline: str) -> None:
        joined = newline.join(lines)
        assume(joined.count(lines[0]) == 1)
        assume(replacement not in joined)
        assume(replacement != lines[0])
        asyncio.run(scenario(lines, replacement, newline))

    property_test()
