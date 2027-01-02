import inspect
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

Outcome = Literal["allow", "deny", "ask"]
PromptAnswer = Literal["allow", "deny", "always"]
PermissionPrompt = Callable[
    [str, dict[str, Any]], PromptAnswer | Awaitable[PromptAnswer]
]
RuleAdded = Callable[["PermissionRule"], None]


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


def always_allow_rule(tool_name: str, arguments: dict[str, Any]) -> PermissionRule:
    arguments_text = json.dumps(arguments, sort_keys=True, default=str)
    if isinstance(arguments.get("path"), str):
        needle = f'"path": {json.dumps(arguments["path"])}'
    elif isinstance(arguments.get("command"), str):
        needle = f'"command": {json.dumps(arguments["command"])}'
    else:
        needle = arguments_text
        pattern = "^" + re.escape(needle) + "$"
        return PermissionRule(tool=tool_name, outcome="allow", pattern=pattern)
    return PermissionRule(
        tool=tool_name,
        outcome="allow",
        pattern=re.escape(needle),
    )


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
        prompt: PermissionPrompt | None = None,
        on_rule_added: RuleAdded | None = None,
    ) -> None:
        self._rules = list(rules)
        self._default = default
        self.interactive = interactive
        self.prompt = prompt
        self._on_rule_added = on_rule_added

    @property
    def rules(self) -> tuple[PermissionRule, ...]:
        return tuple(self._rules)

    @classmethod
    def headless(cls) -> "PermissionPolicy":
        return cls(default="allow", interactive=False)

    def add_rule(self, rule: PermissionRule) -> None:
        self._rules.insert(0, rule)

    def check(
        self, tool_name: str, arguments: dict[str, Any] | None
    ) -> PermissionDecision:
        arguments_text = json.dumps(arguments or {}, sort_keys=True, default=str)
        for rule in self._rules:
            if rule.matches(tool_name, arguments_text):
                return PermissionDecision(outcome=rule.outcome, rule=rule.label)
        return PermissionDecision(outcome=self._default, rule="default")

    async def authorize(
        self, tool_name: str, arguments: dict[str, Any] | None
    ) -> PermissionDecision:
        decision = self.check(tool_name, arguments)
        if decision.outcome != "ask" or not self.interactive or self.prompt is None:
            return decision
        answer = self.prompt(tool_name, arguments or {})
        if inspect.isawaitable(answer):
            answer = await answer
        if answer == "allow":
            return PermissionDecision(outcome="allow", rule="prompt")
        if answer == "always":
            rule = always_allow_rule(tool_name, arguments or {})
            if rule not in self._rules:
                self.add_rule(rule)
                if self._on_rule_added is not None:
                    self._on_rule_added(rule)
            return PermissionDecision(outcome="allow", rule=rule.label)
        return PermissionDecision(outcome="deny", rule="prompt")
