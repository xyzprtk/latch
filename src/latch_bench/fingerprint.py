import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from latch.core.messages import ToolDefinition
from latch_bench.task import Task

IGNORED_TREE_NAMES = {
    ".git",
    ".latch",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".hypothesis",
    ".tox",
    "node_modules",
    ".coverage",
    "htmlcov",
}


class FingerprintError(RuntimeError):
    pass


@dataclass(frozen=True)
class Fingerprint:
    value: str
    dirty: bool
    components: dict[str, str]


def hash_tree(root: Path) -> str:
    root = Path(root)
    digest = hashlib.sha256()
    if not root.exists():
        return digest.hexdigest()
    if root.is_file():
        digest.update(root.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(root.read_bytes())
        return digest.hexdigest()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in IGNORED_TREE_NAMES for part in relative.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def resolve_image_digest(image: str, runtime: str = "docker") -> str:
    result = subprocess.run(
        [runtime, "image", "inspect", "--format", "{{.Id}}", image],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if result.returncode != 0 or not result.stdout.strip():
        raise FingerprintError(f"Could not inspect image {image!r} with {runtime}")
    return result.stdout.strip()


def _git_dirty(repo_root: Path) -> bool:
    if not (repo_root / ".git").exists():
        return False
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "src",
            "bench",
            "pyproject.toml",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    return bool(result.stdout.strip())


def compute_fingerprint(
    *,
    task: Task,
    model: str,
    system_prompt: str,
    tool_definitions: list[ToolDefinition],
    max_output_tokens: int,
    temperature: float | None,
    configuration: str,
    harness: str = "latch",
    reasoning_effort: str | None = None,
    harness_version: str | None = None,
    features: dict[str, Any] | None = None,
    runtime: str = "docker",
    repo_root: Path | None = None,
    image_digest: str | None = None,
    dirty: bool | None = None,
) -> Fingerprint:
    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    digest = image_digest or resolve_image_digest(task.image, runtime)
    components = {
        "harness_source": hash_tree(root / "src" / "latch")
        + hash_tree(root / "src" / "latch_bench"),
        "task_content": hash_tree(task.root),
        "image": digest,
    }
    payload: dict[str, Any] = {
        "model": model,
        "system_prompt": system_prompt,
        "tool_definitions": [tool.model_dump(mode="json") for tool in tool_definitions],
        "max_output_tokens": max_output_tokens,
        "temperature": temperature,
        "configuration": configuration,
        "harness": harness,
        "reasoning_effort": reasoning_effort,
        "harness_version": harness_version,
        "features": features or {},
        "pyproject": hash_tree(root / "pyproject.toml"),
        **components,
    }
    value = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    return Fingerprint(
        value=value,
        dirty=_git_dirty(root) if dirty is None else dirty,
        components=components,
    )
