import hashlib
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from latch.sandbox.workspace import SessionPaths, edited_by_user


@dataclass(frozen=True)
class Verification:
    verdict: Literal["passed", "rejected", "inconclusive"]
    patch_sha256: str


@dataclass(frozen=True)
class ApplyDecision:
    allowed: bool
    reason: str


def patch_digest(patch: str) -> str:
    return hashlib.sha256(patch.encode("utf-8")).hexdigest()


def decide_apply(
    stop_reason: str,
    changed: Sequence[str],
    patch: str,
    verification: Verification | None,
) -> ApplyDecision:
    """Decide whether a session's changes may be written to the original folder."""
    if stop_reason != "completed":
        return ApplyDecision(False, f"the run did not finish ({stop_reason or 'unknown'}).")
    if not changed:
        return ApplyDecision(False, "there are no changes.")
    if verification is None:
        return ApplyDecision(False, "these changes have not been verified.")
    if verification.patch_sha256 != patch_digest(patch):
        return ApplyDecision(False, "the verification is for different changes.")
    if verification.verdict != "passed":
        return ApplyDecision(False, f"verification result: {verification.verdict}.")
    return ApplyDecision(True, "verification passed.")


def apply_command(source: Path, patch: Path) -> str:
    """Return the git command that applies the patch by hand."""
    source = source.resolve()
    command = ["git", "-C", str(source), "apply", "--whitespace=nowarn"]
    # Without --directory, git silently skips the patch in a subfolder of a repository.
    root = next((path for path in (source, *source.parents) if (path / ".git").exists()), source)
    if root != source:
        command.append(f"--directory={source.relative_to(root)}")
    return shlex.join([*command, str(patch)])


def describe_blocked(
    decision: ApplyDecision, source: Path, paths: SessionPaths, changed: list[str]
) -> str:
    lines = [f"Not applied: {decision.reason}"]
    edited = edited_by_user(paths, source, changed)
    if edited:
        lines += [
            f"You also changed: {', '.join(edited)}",
            "The patch would undo your edits to these files, so merge them by hand.",
            f"Patch: {paths.patch}",
            f"Session copy: {paths.workspace}",
        ]
    else:
        lines += [
            "The changes are saved as a patch. Review it, then apply it yourself with:",
            apply_command(source, paths.patch),
        ]
    return "\n".join(lines)
