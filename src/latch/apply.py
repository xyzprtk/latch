import hashlib
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from latch.sandbox.admission import display_name
from latch.sandbox.workspace import SessionPaths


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
    by_hand: Sequence[str],
) -> ApplyDecision:
    """Decide whether a session's changes may be written to the original folder."""
    if stop_reason != "completed":
        return ApplyDecision(False, f"the run did not finish ({stop_reason or 'unknown'}).")
    if not changed:
        return ApplyDecision(False, "there are no changes.")
    if by_hand:
        return ApplyDecision(False, "some files need merging by hand.")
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
    command = ["git", "-c", "core.autocrlf=false", "-C", str(source)]
    command += ["apply", "--whitespace=nowarn"]
    # Without --directory, git silently skips the patch in a subfolder of a repository.
    root = next((path for path in (source, *source.parents) if (path / ".git").exists()), source)
    if root != source:
        command.append(f"--directory={source.relative_to(root)}")
    return shlex.join([*command, str(patch)])


def describe_blocked(
    decision: ApplyDecision, source: Path, paths: SessionPaths, patch: str, by_hand: list[str]
) -> str:
    lines = [f"Not applied: {decision.reason}"]
    if by_hand:
        lines += [
            f"Merge by hand: {', '.join(display_name(name) for name in by_hand)}",
            "Your edits to these files overlap with Latch's, or a link or folder is in the way. "
            "They are not in the patch.",
            f"Session copy: {paths.workspace}",
        ]
    if patch:
        lines += [
            "The changes are saved as a patch. Review it, then apply it yourself with:",
            apply_command(source, paths.patch),
        ]
    return "\n".join(lines)
