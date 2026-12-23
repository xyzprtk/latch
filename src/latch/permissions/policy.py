import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

Outcome = Literal["allow", "deny", "ask"]


@dataclass(frozen=True)
class PermissionRule:
    tool: str
    outcome: Outcome
    pattern: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if self.pattern is not None:
            re.compile(self.pattern)
        if self.outcome not in ("allow", "deny", "ask"):
            raise ValueError(f"Invalid permission outcome: {self.outcome}")

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        base = f"{self.outcome}:{self.tool}"
        if self.pattern:
            return f"{base}:{self.pattern}"
        return base

    def matches(self, tool_name: str, arguments_text: str) -> bool:
        if self.tool not in ("*", tool_name):
            return False
        if self.pattern is None:
            return True
        return re.search(self.pattern, arguments_text) is not None


@dataclass(frozen=True)
class PermissionDecision:
    outcome: Outcome
    rule: str | None


class PermissionPolicy:
    def __init__(
        self,
        rules: Sequence[PermissionRule] = (),
        *,
        default: Outcome = "allow",
        interactive: bool = False,
    ) -> None:
        self._rules = list(rules)
        self._default = default
        self.interactive = interactive

    @classmethod
    def headless(cls) -> "PermissionPolicy":
        return cls(default="allow", interactive=False)

    def check(
        self, tool_name: str, arguments: dict[str, Any] | None
    ) -> PermissionDecision:
        arguments_text = json.dumps(arguments or {}, sort_keys=True, default=str)
        for rule in self._rules:
            if rule.matches(tool_name, arguments_text):
                return PermissionDecision(outcome=rule.outcome, rule=rule.label)
        return PermissionDecision(outcome=self._default, rule="default")
