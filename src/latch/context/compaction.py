from dataclasses import dataclass
from typing import Literal

from latch.context.tokens import estimate_request_base_tokens
from latch.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
)
from latch.models.base import ModelRequest

CLEARED_PREFIX = "[tool result cleared"
SUMMARY_SYSTEM_PROMPT = (
    "You compact a coding agent conversation into a short summary. Preserve the "
    "goal, key facts discovered, decisions made, files changed, tests run and "
    "their outcomes, errors still unresolved, and the next useful step. "
    "List the files changed and tests run explicitly. Be concise and factual."
)


def cleared_placeholder(tool_call_id: str, original_chars: int) -> str:
    return (
        f"{CLEARED_PREFIX}: {original_chars} characters; "
        f"tool_call_id={tool_call_id}]"
    )


def summary_message_content(summary: str, harness_notes: str) -> str:
    content = f"[Conversation summary of earlier work]\n{summary.strip()}"
    if harness_notes.strip():
        content += f"\n\n[Harness record]\n{harness_notes.strip()}"
    return content


@dataclass(frozen=True)
class ContextConfig:
    window_tokens: int = 1_000_000
    clear_threshold: float = 0.75
    clear_target: float = 0.60
    compact_threshold: float = 0.85
    keep_recent_messages: int = 8
    keep_recent_tool_results: int = 3
    min_compact_older_tokens: int = 256
    clear_enabled: bool = True
    compact_enabled: bool = True
    safety_factor: float = 1.1

    def __post_init__(self) -> None:
        if self.window_tokens < 1:
            raise ValueError("window_tokens must be positive")
        if self.min_compact_older_tokens < 0:
            raise ValueError("min_compact_older_tokens cannot be negative")
        if not 0.0 < self.clear_threshold <= 1.0:
            raise ValueError("clear_threshold must be in (0, 1]")
        if not 0.0 < self.clear_target <= 1.0:
            raise ValueError("clear_target must be in (0, 1]")
        if not 0.0 < self.compact_threshold <= 1.0:
            raise ValueError("compact_threshold must be in (0, 1]")
        if self.keep_recent_messages < 1:
            raise ValueError("keep_recent_messages must be positive")
        if self.keep_recent_tool_results < 0:
            raise ValueError("keep_recent_tool_results cannot be negative")
        if self.safety_factor < 1.0:
            raise ValueError("safety_factor must be at least 1.0")


@dataclass(frozen=True)
class ContextEdit:
    action: Literal["cleared", "compacted"]
    description: str
    tokens_before: int
    tokens_after: int
    summary: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    usage_estimated: bool = False
    cleared_tool_call_ids: tuple[str, ...] = ()
    compacted_start_index: int | None = None
    summary_message: str | None = None


class ContextManager:
    def __init__(self, config: ContextConfig | None = None) -> None:
        self.config = config or ContextConfig()
        self.calibration = self.config.safety_factor

    def base_input_tokens(
        self, messages: list[Message], tools: list[ToolDefinition]
    ) -> int:
        return estimate_request_base_tokens(messages, tools)

    def estimated_input_tokens(
        self, messages: list[Message], tools: list[ToolDefinition]
    ) -> int:
        base = self.base_input_tokens(messages, tools)
        return max(1, int(base * self.calibration)) if base else 0

    def estimated_request_tokens(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
        max_output_tokens: int | None,
    ) -> int:
        return self.estimated_input_tokens(messages, tools) + (max_output_tokens or 0)

    def update_calibration(
        self,
        *,
        estimated_base_input: int,
        actual_input_tokens: int,
    ) -> None:
        if estimated_base_input <= 0 or actual_input_tokens <= 0:
            return
        ratio = actual_input_tokens / estimated_base_input
        self.calibration = max(
            self.config.safety_factor,
            ratio * self.config.safety_factor,
        )

    def maybe_clear(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
        *,
        max_output_tokens: int | None,
        force: bool = False,
    ) -> ContextEdit | None:
        if not self.config.clear_enabled:
            return None
        config = self.config
        tokens_before = self.estimated_request_tokens(messages, tools, max_output_tokens)
        if not force and tokens_before <= config.clear_threshold * config.window_tokens:
            return None
        tool_indices = [
            index
            for index, message in enumerate(messages)
            if isinstance(message, ToolResultMessage)
        ]
        if force:
            candidates = tool_indices
        elif config.keep_recent_tool_results:
            candidates = tool_indices[: -config.keep_recent_tool_results]
        else:
            candidates = tool_indices
        eligible: list[int] = []
        for index in candidates:
            message = messages[index]
            if isinstance(message, ToolResultMessage) and not message.content.startswith(
                CLEARED_PREFIX
            ):
                eligible.append(index)
        if not tool_indices:
            return None
        target = 0.0 if force else config.clear_target * config.window_tokens
        cleared_ids: list[str] = []

        def clear_until(indices: list[int], limit: float) -> None:
            for index in indices:
                if self.estimated_request_tokens(messages, tools, max_output_tokens) <= limit:
                    break
                message = messages[index]
                if not isinstance(message, ToolResultMessage):
                    continue
                if message.content.startswith(CLEARED_PREFIX):
                    continue
                placeholder = cleared_placeholder(message.tool_call_id, len(message.content))
                if len(placeholder) >= len(message.content):
                    continue
                messages[index] = ToolResultMessage(
                    tool_call_id=message.tool_call_id,
                    content=placeholder,
                    is_error=message.is_error,
                    truncated=message.truncated,
                )
                cleared_ids.append(message.tool_call_id)

        clear_until(eligible, target)
        if (
            self.estimated_request_tokens(messages, tools, max_output_tokens)
            > config.window_tokens
        ):
            remaining = [
                index
                for index, message in enumerate(messages)
                if isinstance(message, ToolResultMessage)
                and index not in eligible
                and not message.content.startswith(CLEARED_PREFIX)
            ]
            clear_until(remaining, config.window_tokens)
        tokens_after = self.estimated_request_tokens(messages, tools, max_output_tokens)
        if not cleared_ids:
            return None
        return ContextEdit(
            action="cleared",
            description=f"Cleared {len(cleared_ids)} old tool result(s) from context",
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            cleared_tool_call_ids=tuple(cleared_ids),
        )

    def should_compact(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
        *,
        max_output_tokens: int | None,
        force: bool = False,
    ) -> bool:
        if not self.config.compact_enabled:
            return False
        split = self.compaction_split(messages)
        if split is None:
            return False
        if force:
            return True
        older_tokens = estimate_request_base_tokens(split[1], [])
        if older_tokens < self.config.min_compact_older_tokens:
            return False
        current = self.estimated_request_tokens(messages, tools, max_output_tokens)
        return current > self.config.compact_threshold * self.config.window_tokens

    def compaction_split(
        self, messages: list[Message]
    ) -> tuple[int, list[Message]] | None:
        if len(messages) <= 2:
            return None
        start = max(2, len(messages) - self.config.keep_recent_messages)
        while start > 2 and isinstance(messages[start], ToolResultMessage):
            start -= 1
        if start <= 2 or start >= len(messages):
            return None
        older = messages[2:start]
        if not older:
            return None
        return start, older

    def apply_compaction(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
        *,
        start_index: int,
        summary: str,
        harness_notes: str,
        max_output_tokens: int | None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        cost_usd: float = 0.0,
        usage_estimated: bool = False,
    ) -> tuple[list[Message], ContextEdit]:
        tokens_before = self.estimated_request_tokens(messages, tools, max_output_tokens)
        removed_count = max(start_index - 2, 0)
        content = summary_message_content(summary, harness_notes)
        compressed = [
            messages[0],
            messages[1],
            UserMessage(content=content),
            *messages[start_index:],
        ]
        tokens_after = self.estimated_request_tokens(compressed, tools, max_output_tokens)
        edit = ContextEdit(
            action="compacted",
            description=f"Summarized {removed_count} earlier message(s) into one summary",
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            summary=summary,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            cost_usd=cost_usd,
            usage_estimated=usage_estimated,
            compacted_start_index=start_index,
            summary_message=content,
        )
        return compressed, edit


def build_summary_request(
    *,
    model: str,
    older_messages: list[Message],
    session_id: str,
    max_output_tokens: int = 1024,
    reasoning_effort: str | None = None,
) -> ModelRequest:
    transcript_parts = []
    for message in older_messages:
        role = message.role
        if isinstance(message, ToolResultMessage):
            transcript_parts.append(
                f"{role} ({message.tool_call_id}): {message.content}"
            )
        elif isinstance(message, AssistantMessage):
            text = message.content or ""
            calls = ", ".join(
                f"{call.name}({call.raw_arguments})" for call in message.tool_calls
            )
            if calls:
                text = f"{text}\n[tool calls: {calls}]".strip()
            transcript_parts.append(f"{role}: {text}")
        else:
            text = getattr(message, "content", "") or ""
            transcript_parts.append(f"{role}: {text}")
    transcript = "\n\n".join(transcript_parts)
    return ModelRequest(
        model=model,
        messages=[
            SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
            UserMessage(content=transcript),
        ],
        tools=[],
        max_output_tokens=max_output_tokens,
        temperature=None,
        reasoning_effort=reasoning_effort,
        session_id=session_id,
    )
