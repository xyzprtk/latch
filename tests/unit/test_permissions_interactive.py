import asyncio
from pathlib import Path

import pytest

from latch.permissions.policy import (
    PermissionPolicy,
    PermissionRule,
    PromptAnswer,
    always_allow_rule,
)
from latch.permissions.store import (
    PermissionStoreError,
    append_rule,
    load_rules,
    save_rules,
)


def test_always_allow_rule_scopes_path_and_command() -> None:
    path_rule = always_allow_rule("edit_file", {"path": "tests/test_app.py", "old_text": "a"})
    assert path_rule.tool == "edit_file"
    assert path_rule.outcome == "allow"
    assert path_rule.pattern is not None
    assert path_rule.matches("edit_file", '{"path": "tests/test_app.py", "old_text": "b"}')
    assert not path_rule.matches("edit_file", '{"path": "other.py"}')

    command_rule = always_allow_rule("bash", {"command": "pytest -q"})
    assert command_rule.matches("bash", '{"command": "pytest -q"}')
    assert not command_rule.matches("bash", '{"command": "rm -rf /"}')

    exact = always_allow_rule("echo", {"message": "hello"})
    assert exact.matches("echo", '{"message": "hello"}')
    assert not exact.matches("echo", '{"message": "bye"}')


async def test_interactive_policy_prompts_and_records_always_rule() -> None:
    answers = iter(["allow", "always", "deny"])
    added: list[PermissionRule] = []
    policy = PermissionPolicy(
        [],
        default="ask",
        interactive=True,
        prompt=lambda tool, arguments: next(answers),  # type: ignore[arg-type,return-value]
        on_rule_added=added.append,
    )
    first = await policy.authorize("write_file", {"path": "a.py", "content": "x"})
    assert first.outcome == "allow"
    assert first.rule == "prompt"
    assert policy.rules == ()

    second = await policy.authorize("write_file", {"path": "a.py", "content": "y"})
    assert second.outcome == "allow"
    assert second.rule is not None and second.rule.startswith("allow:write_file:")
    assert len(added) == 1
    assert len(policy.rules) == 1
    third = await policy.authorize("write_file", {"path": "a.py", "content": "z"})
    assert third.outcome == "allow"
    assert third.rule == second.rule
    assert len(added) == 1

    denied = await policy.authorize("bash", {"command": "rm -rf /"})
    assert denied.outcome == "deny"
    assert denied.rule == "prompt"


async def test_permission_policy_without_prompt_leaves_ask_unresolved() -> None:
    policy = PermissionPolicy([], default="ask", interactive=True)
    assert (await policy.authorize("bash", {"command": "ls"})).outcome == "ask"
    headless = PermissionPolicy([], default="ask", interactive=False)
    assert (await headless.authorize("bash", {"command": "ls"})).outcome == "ask"


async def test_interactive_policy_waits_for_an_async_prompt() -> None:
    async def prompt(tool: str, arguments: dict[str, object]) -> PromptAnswer:
        del tool, arguments
        await asyncio.sleep(0)
        return "always"

    policy = PermissionPolicy([], default="ask", interactive=True, prompt=prompt)
    decision = await policy.authorize("bash", {"command": "ls"})
    assert decision.outcome == "allow"
    assert len(policy.rules) == 1


def test_permission_store_round_trip_and_append(tmp_path: Path) -> None:
    path = tmp_path / "permissions.json"
    assert load_rules(path) == []
    rule = always_allow_rule("edit_file", {"path": "app.py"})
    rules = append_rule(path, rule)
    assert rules == [rule]
    assert append_rule(path, rule) == [rule]
    assert load_rules(path) == [rule]
    save_rules(path, [rule, PermissionRule(tool="bash", outcome="deny", name="no-bash")])
    assert len(load_rules(path)) == 2

    path.write_text("not json", encoding="utf-8")
    with pytest.raises(PermissionStoreError):
        load_rules(path)
    path.write_text('{"tool": "bash"}', encoding="utf-8")
    with pytest.raises(PermissionStoreError):
        load_rules(path)
    path.write_text('[{"tool": "bash", "outcome": "maybe"}]', encoding="utf-8")
    with pytest.raises(PermissionStoreError):
        load_rules(path)
