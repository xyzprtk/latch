import shutil
from dataclasses import replace
from pathlib import Path

from latch.core.messages import ToolDefinition
from latch_bench.fingerprint import compute_fingerprint, hash_tree
from latch_bench.task import load_tasks


def _fingerprint(task, **overrides):  # type: ignore[no-untyped-def]
    values = {
        "task": task,
        "model": "deepseek-v4.1-flash",
        "system_prompt": "prompt",
        "tool_definitions": [
            ToolDefinition(name="bash", description="run", parameters={"type": "object"})
        ],
        "max_output_tokens": 2048,
        "temperature": None,
        "configuration": "full",
        "runtime": "docker",
        "image_digest": "sha256:image",
        "dirty": False,
    }
    values.update(overrides)
    return compute_fingerprint(**values)


def test_fingerprint_is_stable_and_changes_with_inputs() -> None:
    task = load_tasks()[0]
    first = _fingerprint(task)
    second = _fingerprint(task)
    assert first.value == second.value
    assert first.dirty is False

    assert _fingerprint(task, model="glm-5.3-flash").value != first.value
    assert _fingerprint(task, system_prompt="different").value != first.value
    assert _fingerprint(task, configuration="minimal").value != first.value
    assert _fingerprint(task, image_digest="sha256:other").value != first.value
    assert (
        _fingerprint(
            task,
            tool_definitions=[
                ToolDefinition(
                    name="bash", description="changed", parameters={"type": "object"}
                )
            ],
        ).value
        != first.value
    )
    assert _fingerprint(task, harness="opencode").value != first.value
    assert _fingerprint(task, reasoning_effort="high").value != first.value
    assert _fingerprint(task, harness_version="2.4.1").value != first.value
    assert _fingerprint(task, dirty=True).dirty is True
    assert _fingerprint(task, dirty=True).value == first.value


def test_fingerprint_changes_with_task_hidden_content(tmp_path: Path) -> None:
    task = load_tasks()[0]
    copied_root = tmp_path / "task"
    shutil.copytree(task.root, copied_root)
    copied_task = replace(task, root=copied_root)
    before = _fingerprint(copied_task).value
    mutant = copied_root / "hidden" / "mutants" / "mutant_01.patch"
    mutant.write_text(mutant.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")
    after = _fingerprint(copied_task).value
    assert after != before


def test_hash_tree_changes_with_uncommitted_style_content(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    first = hash_tree(root)
    (root / "a.py").write_text("x = 2\n", encoding="utf-8")
    second = hash_tree(root)
    assert first != second
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "a.pyc").write_bytes(b"ignored")
    assert hash_tree(root) == second
