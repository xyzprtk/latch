import fnmatch
import os
import re
import stat
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

IGNORED_NAMES = {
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
SECRET_FOLDERS = {".ssh", ".aws", ".azure", ".gcloud", ".gnupg", ".kube", ".docker"}
SECRET_FILES = (
    ".env",
    ".env.*",
    "*.env",
    ".envrc",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".pgpass",
    ".htpasswd",
    ".git-credentials",
    "credentials",
    "credentials.json",
    "service-account*.json",
    "service_account*.json",
    "secrets.json",
    "secrets.toml",
    "secrets.yaml",
    "secrets.yml",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.keystore",
    "*.kdbx",
    "*.tfstate",
    "*.tfstate.*",
    "*.tfvars",
)
NOT_SECRET = ("*.example", "*.sample", "*.template", "*.pub")
PRIVATE_KEY = re.compile(rb"\s*-----BEGIN [A-Z ]*PRIVATE KEY( BLOCK)?-----")

SECRET = "may hold secrets"
IGNORED = "ignored by Git"


class WorkspaceError(RuntimeError):
    pass


@dataclass
class Admission:
    files: list[str] = field(default_factory=list)
    links: dict[str, str] = field(default_factory=dict)
    left_out: dict[str, str] = field(default_factory=dict)


def display_name(name: str) -> str:
    return name if name.isprintable() else repr(name)[1:-1]


def is_ignored(relative: str) -> bool:
    return any(part in IGNORED_NAMES for part in relative.split("/"))


def is_secret(relative: str) -> bool:
    *folders, name = relative.lower().split("/")
    if any(folder in SECRET_FOLDERS for folder in folders):
        return True
    if any(fnmatch.fnmatchcase(name, pattern) for pattern in NOT_SECRET):
        return False
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in SECRET_FILES)


def run_git(arguments: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[bytes] | None:
    """Run git without letting the project's own settings start other programs."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    try:
        return subprocess.run(
            ["git", "-c", "core.fsmonitor=false", *arguments],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        )
    except OSError:
        return None


def walk(root: Path, start: str = "") -> Iterator[str]:
    """List files and links below root without following links."""
    for folder, folders, names in os.walk(root / start):
        folders[:] = sorted(name for name in folders if name not in IGNORED_NAMES)
        linked = [name for name in folders if os.path.islink(os.path.join(folder, name))]
        for name in sorted([*names, *linked]):
            if name not in IGNORED_NAMES:
                yield Path(folder, name).relative_to(root).as_posix()


def _git_list(source: Path, *options: str) -> list[str] | None:
    result = run_git(["ls-files", "-z", *options, "--exclude-standard"], source)
    if result is None or result.returncode != 0:
        return None
    return [os.fsdecode(name) for name in result.stdout.split(b"\0") if name]


def _candidates(source: Path) -> tuple[list[str], list[str]]:
    """Return the files to consider and the paths that Git ignores."""
    whole_project_ignored = run_git(["check-ignore", "-q", "."], source)
    if whole_project_ignored is None or whole_project_ignored.returncode == 0:
        return list(walk(source)), []
    listed = _git_list(source, "--cached", "--others")
    ignored = _git_list(source, "--others", "--ignored", "--directory")
    if listed is None or ignored is None:
        return list(walk(source)), []
    return listed, ignored


def _included(source: Path, include: Sequence[str]) -> Iterator[str]:
    for name in include:
        path = Path(os.path.normpath(source / name))
        if path == source or not path.is_relative_to(source) or not os.path.lexists(path):
            raise WorkspaceError(f"--include path is not inside the folder: {name}")
        relative = path.relative_to(source).as_posix()
        if path.is_dir() and not path.is_symlink():
            yield from walk(source, relative)
        else:
            yield relative


def _leaves(link: Path, source: Path) -> bool:
    try:
        return not link.resolve(strict=True).is_relative_to(source)
    except FileNotFoundError:
        return not link.resolve().is_relative_to(source)
    except (OSError, RuntimeError):
        return True


def _reason_to_leave_out(source: Path, relative: str, info: os.stat_result) -> str | None:
    path = source / relative
    if any((source / parent).is_symlink() for parent in Path(relative).parents):
        return "inside a linked folder"
    if stat.S_ISLNK(info.st_mode):
        if os.path.isabs(os.readlink(path)) or _leaves(path, source):
            return "link that leaves the folder"
    elif stat.S_ISDIR(info.st_mode):
        return "separate repository"
    elif not stat.S_ISREG(info.st_mode):
        return "not a regular file"
    return None


def admit(source: Path, include: Sequence[str] = ()) -> Admission:
    """Choose what a session may see: tracked and new files, without secrets or unsafe links."""
    admission = Admission()
    listed, ignored = _candidates(source)
    for relative in sorted({*listed, *_included(source, include)}):
        relative = relative.rstrip("/")
        if is_ignored(relative):
            continue
        try:
            info = os.lstat(source / relative)
        except FileNotFoundError:
            continue
        reason = SECRET if is_secret(relative) else _reason_to_leave_out(source, relative, info)
        if reason is not None:
            admission.left_out[relative] = reason
        elif stat.S_ISLNK(info.st_mode):
            admission.links[relative] = os.readlink(source / relative)
        else:
            admission.files.append(relative)
    admitted = {*admission.files, *admission.links}
    for name in ignored:
        relative = name.rstrip("/")
        if not is_ignored(relative) and relative not in admitted:
            admission.left_out.setdefault(relative, SECRET if is_secret(relative) else IGNORED)
    return admission
