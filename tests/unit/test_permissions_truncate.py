from latch.permissions.policy import PermissionPolicy, PermissionRule
from latch.tools.truncate import cap_output


def test_policy_matches_rules_in_order_and_by_pattern() -> None:
    policy = PermissionPolicy(
        [
            PermissionRule(tool="bash", outcome="deny", pattern="rm -rf"),
            PermissionRule(tool="bash", outcome="allow"),
            PermissionRule(tool="*", outcome="deny"),
        ],
        default="allow",
    )
    denied = policy.check("bash", {"command": "rm -rf /tmp/x"})
    assert denied.outcome == "deny"
    assert denied.rule == "deny:bash:rm -rf"
    allowed = policy.check("bash", {"command": "pytest"})
    assert allowed.outcome == "allow"
    assert allowed.rule == "allow:bash"
    other = policy.check("read_file", {"path": "a.py"})
    assert other.outcome == "deny"
    assert other.rule == "deny:*"
    fallback = PermissionPolicy([], default="ask").check("read_file", {})
    assert fallback.outcome == "ask"
    assert fallback.rule == "default"


def test_policy_named_rule_and_headless_default() -> None:
    rule = PermissionRule(tool="bash", outcome="deny", name="no-shell")
    assert rule.label == "no-shell"
    assert PermissionPolicy.headless().check("anything", {}).outcome == "allow"


def test_truncate_short_text_is_unchanged() -> None:
    capped = cap_output("hello", "/artifacts/x.txt")
    assert capped.content == "hello"
    assert capped.truncated is False


def test_truncate_lines_keeps_head_tail_and_path() -> None:
    text = "\n".join(f"line {number}" for number in range(1, 501))
    capped = cap_output(text, "/artifacts/tool-call_1.txt", max_lines=100)
    assert capped.truncated is True
    assert "line 1" in capped.content
    assert "line 500" in capped.content
    assert "line 250" not in capped.content
    assert "400 lines omitted" in capped.content
    assert "/artifacts/tool-call_1.txt" in capped.content


def test_truncate_huge_single_line_by_chars() -> None:
    text = "a" * 1000 + "b" * 1000
    capped = cap_output(text, "/artifacts/x.txt", max_chars=300)
    assert capped.truncated is True
    assert capped.content.startswith("a")
    assert capped.content.endswith("b")
    assert "characters omitted" in capped.content
    assert "/artifacts/x.txt" in capped.content
