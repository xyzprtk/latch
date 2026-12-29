import json
from pathlib import Path
from typing import Any

from latch.permissions.policy import PermissionRule


class PermissionStoreError(ValueError):
    pass


def load_rules(path: Path) -> list[PermissionRule]:
    path = Path(path)
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PermissionStoreError(f"Could not read permission rules from {path}: {exc}") from exc
    if not isinstance(raw, list):
        raise PermissionStoreError(f"Permission rules in {path} must be a JSON list")
    rules: list[PermissionRule] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise PermissionStoreError(f"Permission rule {index} in {path} must be an object")
        try:
            tool = item["tool"]
            outcome = item["outcome"]
            pattern = item.get("pattern")
            name = item.get("name")
            if not isinstance(tool, str) or not isinstance(outcome, str):
                raise TypeError("tool and outcome must be strings")
            if pattern is not None and not isinstance(pattern, str):
                raise TypeError("pattern must be a string")
            if name is not None and not isinstance(name, str):
                raise TypeError("name must be a string")
            rules.append(
                PermissionRule(
                    tool=tool,
                    outcome=outcome,  # type: ignore[arg-type]
                    pattern=pattern,
                    name=name,
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PermissionStoreError(
                f"Invalid permission rule {index} in {path}: {exc}"
            ) from exc
    return rules


def save_rules(path: Path, rules: list[PermissionRule]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: list[dict[str, Any]] = [
        {
            "tool": rule.tool,
            "outcome": rule.outcome,
            "pattern": rule.pattern,
            "name": rule.name,
        }
        for rule in rules
    ]
    temp = path.with_name(f"{path.name}.tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def append_rule(path: Path, rule: PermissionRule) -> list[PermissionRule]:
    rules = load_rules(path)
    if rule not in rules:
        rules.append(rule)
        save_rules(path, rules)
    return rules
