import hashlib
import mimetypes
import posixpath
import re

from pydantic import BaseModel, Field

from latch.sandbox.base import SandboxFileError, SandboxPathError
from latch.secrets import HIDDEN
from latch.tools.base import ToolContext, ToolResult

MAX_READ_LINES = 200


class FileDecodeError(ValueError):
    pass


class BinaryFileError(FileDecodeError):
    pass


def _is_binary(data: bytes) -> bool:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return False
    return b"\x00" in data[:8192]


def decode_text(data: bytes) -> tuple[str, str]:
    if _is_binary(data):
        raise BinaryFileError("binary file")
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig"), "utf-8-sig"
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), "utf-16"
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    try:
        return data.decode("cp1252"), "cp1252"
    except UnicodeDecodeError:
        return data.decode("latin-1"), "latin-1"


def _normalize_path(path: str) -> str:
    if path == "/workspace":
        path = "."
    elif path.startswith("/workspace/"):
        path = path[len("/workspace/") :]
    return posixpath.normpath(path)


def _newline_style(text: str) -> str:
    if "\r\n" in text:
        return "\r\n"
    if "\r" in text and "\n" not in text:
        return "\r"
    return "\n"


def _match_newlines(replacement: str, source: str) -> str:
    style = _newline_style(source)
    normalized = replacement.replace("\r\n", "\n").replace("\r", "\n")
    if style == "\r\n":
        return normalized.replace("\n", "\r\n")
    if style == "\r":
        return normalized.replace("\n", "\r")
    return normalized


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _binary_error(path: str, data: bytes) -> ToolResult:
    mime = mimetypes.guess_type(path)[0] or "unknown type"
    return ToolResult(
        content=f"Binary file {path!r} ({len(data)} bytes, {mime}) refused.",
        is_error=True,
    )


def _error_from_path(path: str, exc: Exception) -> ToolResult:
    return ToolResult(content=f"{path!r}: {exc}", is_error=True)


def _hidden_error(path: str) -> ToolResult:
    return ToolResult(
        content=(
            f"{path!r} was not changed: the text contains {HIDDEN}, which stands for a secret. "
            "Writing it would replace the real value. Use edit_file on the lines around it."
        ),
        is_error=True,
    )


class ReadFileInput(BaseModel):
    path: str
    start_line: int = Field(default=1, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class ReadFileTool:
    name = "read_file"
    description = (
        "Read a text file from the workspace with line numbers. "
        "Use start_line and end_line to page through large files. Binary files are refused."
    )
    input_model: type[BaseModel] = ReadFileInput
    read_only = True

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        if not isinstance(args, ReadFileInput):
            raise TypeError("ReadFileTool requires ReadFileInput")
        path = _normalize_path(args.path)
        try:
            data = await ctx.sandbox.read_file(path)
        except (SandboxPathError, SandboxFileError) as exc:
            return _error_from_path(path, exc)
        if _is_binary(data):
            return _binary_error(path, data)
        try:
            text, encoding = decode_text(data)
        except FileDecodeError as exc:
            return ToolResult(content=f"{path!r}: {exc}", is_error=True)
        lines = text.splitlines()
        total = len(lines)
        if total == 0:
            ctx.state.read_hashes[path] = _sha256(data)
            return ToolResult(content=f"File: {path} (0 lines, encoding {encoding})")
        if args.start_line > total:
            return ToolResult(
                content=f"start_line {args.start_line} is past the end of {path!r} ({total} lines)",
                is_error=True,
            )
        end = args.end_line if args.end_line is not None else total
        if end < args.start_line:
            return ToolResult(
                content=f"end_line {end} is before start_line {args.start_line}",
                is_error=True,
            )
        capped_end = min(end, args.start_line + MAX_READ_LINES - 1, total)
        numbered = [
            f"{line_no:>5}  {lines[line_no - 1]}"
            for line_no in range(args.start_line, capped_end + 1)
        ]
        header = f"File: {path} ({total} lines, encoding {encoding})"
        footer = ""
        if capped_end < total or args.start_line > 1:
            footer = (
                f"\n[Showing lines {args.start_line}-{capped_end} of {total}. "
                "Use start_line and end_line to read more.]"
            )
        ctx.state.read_hashes[path] = _sha256(data)
        return ToolResult(content=header + "\n" + "\n".join(numbered) + footer)


class WriteFileInput(BaseModel):
    path: str
    content: str


class WriteFileTool:
    name = "write_file"
    description = (
        "Create a file or replace its full contents in the workspace. "
        "Preserves the existing encoding and line endings when replacing a text file."
    )
    input_model: type[BaseModel] = WriteFileInput
    read_only = False

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        if not isinstance(args, WriteFileInput):
            raise TypeError("WriteFileTool requires WriteFileInput")
        path = _normalize_path(args.path)
        if HIDDEN in args.content:
            return _hidden_error(path)
        try:
            existing: bytes | None = await ctx.sandbox.read_file(path)
        except SandboxFileError:
            existing = None
        encoding = "utf-8"
        content = args.content
        if existing is not None:
            if _is_binary(existing):
                return _binary_error(path, existing)
            try:
                old_text, encoding = decode_text(existing)
            except FileDecodeError as exc:
                return ToolResult(content=f"{path!r}: {exc}", is_error=True)
            content = _match_newlines(content, old_text)
        data = content.encode(encoding)
        try:
            await ctx.sandbox.write_file(path, data)
        except (SandboxPathError, SandboxFileError) as exc:
            return _error_from_path(path, exc)
        ctx.state.read_hashes[path] = _sha256(data)
        return ToolResult(content=f"Wrote {len(data)} bytes to {path}.")


class EditFileInput(BaseModel):
    path: str
    old_text: str = Field(min_length=1)
    new_text: str


class EditFileTool:
    name = "edit_file"
    description = (
        "Replace one exact piece of text in a file. The text must appear exactly once. "
        "Read the file first; the file must not have changed since that read."
    )
    input_model: type[BaseModel] = EditFileInput
    read_only = False

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        if not isinstance(args, EditFileInput):
            raise TypeError("EditFileTool requires EditFileInput")
        path = _normalize_path(args.path)
        if HIDDEN in args.old_text or HIDDEN in args.new_text:
            return _hidden_error(path)
        recorded = ctx.state.read_hashes.get(path)
        if recorded is None:
            return ToolResult(
                content=f"File {path!r} has not been read yet. Read it before editing.",
                is_error=True,
            )
        try:
            data = await ctx.sandbox.read_file(path)
        except (SandboxPathError, SandboxFileError) as exc:
            return _error_from_path(path, exc)
        if _sha256(data) != recorded:
            return ToolResult(
                content=(
                    f"File {path!r} changed since it was last read. "
                    "Read it again before editing."
                ),
                is_error=True,
            )
        if _is_binary(data):
            return _binary_error(path, data)
        try:
            text, encoding = decode_text(data)
        except FileDecodeError as exc:
            return ToolResult(content=f"{path!r}: {exc}", is_error=True)
        old_text = _match_newlines(args.old_text, text)
        occurrences = text.count(old_text)
        if occurrences == 0:
            normalized_old = re.sub(r"\s+", " ", args.old_text).strip()
            normalized_text = re.sub(r"\s+", " ", text)
            near = normalized_old and normalized_old in normalized_text
            message = f"old_text was not found in {path!r}."
            if near:
                message += " A near match exists with different whitespace; check the exact text."
            return ToolResult(content=message, is_error=True)
        if occurrences > 1:
            return ToolResult(
                content=(
                    f"old_text appears {occurrences} times in {path!r}. "
                    "Include more surrounding text so it matches exactly once."
                ),
                is_error=True,
            )
        replacement = _match_newlines(args.new_text, text)
        updated = text.replace(old_text, replacement, 1)
        new_data = updated.encode(encoding)
        try:
            await ctx.sandbox.write_file(path, new_data)
        except (SandboxPathError, SandboxFileError) as exc:
            return _error_from_path(path, exc)
        ctx.state.read_hashes[path] = _sha256(new_data)
        return ToolResult(content=f"Edited {path}: replaced 1 occurrence.")
