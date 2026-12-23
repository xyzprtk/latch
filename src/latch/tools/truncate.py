from dataclasses import dataclass

DEFAULT_MAX_CHARS = 8000
DEFAULT_MAX_LINES = 200


@dataclass(frozen=True)
class CappedOutput:
    content: str
    truncated: bool


def cap_output(
    text: str,
    display_path: str,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_lines: int = DEFAULT_MAX_LINES,
) -> CappedOutput:
    if len(text) <= max_chars and text.count("\n") + 1 <= max_lines:
        return CappedOutput(content=text, truncated=False)

    lines = text.splitlines()
    if len(lines) > max_lines:
        head_count = max_lines // 2
        tail_count = max_lines - head_count
        omitted = len(lines) - max_lines
        notice = f"... [{omitted} lines omitted. Full output saved at {display_path}] ..."
        body = "\n".join([*lines[:head_count], notice, *lines[-tail_count:]])
        if len(body) <= max_chars:
            return CappedOutput(content=body, truncated=True)

    head_chars = max_chars // 2
    tail_chars = max_chars - head_chars
    omitted_chars = max(len(text) - max_chars, 0)
    notice = (
        f"\n... [{omitted_chars} characters omitted. "
        f"Full output saved at {display_path}] ...\n"
    )
    return CappedOutput(
        content=text[:head_chars] + notice + text[-tail_chars:],
        truncated=True,
    )
