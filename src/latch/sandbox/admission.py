import fnmatch
import os
import re
import stat
import subprocess
import tempfile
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
SECRET_FOLDERS = {".ssh", ".aws", ".azure", ".gcloud", ".gnupg", ".kube", ".docker", ".env"}
SECRET_FILES = (
    ".env*",
    "*.env",
    "*.env.*",
    ".netrc",
    ".terraformrc",
    ".npmrc",
    ".yarnrc.yml",
    ".pypirc",
    ".pgpass",
    ".htpasswd",
    ".git-credentials",
    ".dockercfg",
    "kubeconfig",
    "*.kubeconfig",
    "auth.json",
    "token.json",
    "client_secret*.json",
    "application_default_credentials.json",
    "service*account*.json",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "*.pem",
    "*.key",
    "*.ppk",
    "*.ovpn",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.keystore",
    "*.kdbx",
    "*.tfstate",
    "*.tfstate.*",
    "*.tfvars",
    "*.tfvars.json",
)
SECRET_STEMS = {"secret", "secrets", "credential", "credentials"}
NOT_SECRET = ("*.example", "*.sample", "*.template", "*.pub")
SOURCE_SUFFIXES = {".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".md", ".rst"}
PRIVATE_KEY = re.compile(
    rb"^(\xef\xbb\xbf)?[ \t]*(-----BEGIN [A-Z ]*PRIVATE KEY( BLOCK)?-----"
    rb"|---- BEGIN SSH2 ENCRYPTED PRIVATE KEY ----|PuTTY-User-Key-File-)",
    re.MULTILINE,
)

SECRET = "may hold secrets"
IGNORED = "ignored by Git"
UNREADABLE = "cannot be read"
NESTED = "separate repository"

GIT_ENVIRONMENT = ("PATH", "HOME", "XDG_CONFIG_HOME", "TMPDIR")
GIT_TIMEOUT_S = 120.0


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
    stem, suffix = os.path.splitext(name.removeprefix("."))
    if stem in SECRET_STEMS and suffix not in SOURCE_SUFFIXES:
        return True
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in SECRET_FILES)


def holds_private_key(relative: str, data: bytes) -> bool:
    """Look for a private key. Source files often hold test keys, so only their start counts."""
    if Path(relative).suffix.lower() in SOURCE_SUFFIXES:
        return PRIVATE_KEY.match(data.lstrip()) is not None
    return PRIVATE_KEY.search(data) is not None


def check_folders(source: Path, state_dir: Path) -> None:
    """Refuse folders that Latch cannot use, before anything is written or sent."""
    source, state = Path(source).resolve(), Path(state_dir).resolve()
    if state.is_relative_to(source) or source.is_relative_to(state):
        raise WorkspaceError(
            f"The state folder {state} and the project {source} must not be inside each other"
        )
    try:
        str(source).encode()
    except UnicodeEncodeError as exc:
        raise WorkspaceError(
            f"The path of the project is not valid UTF-8: {display_name(str(source))}"
        ) from exc


def run_git(arguments: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[bytes]:
    """Run git so that the project's own settings cannot start other programs.

    fsmonitor and fetching missing objects both can. Git also gets no secrets from
    Latch's environment.
    """
    env = {key: os.environ[key] for key in GIT_ENVIRONMENT if key in os.environ}
    env |= {"GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "none", "LC_ALL": "C"}
    try:
        return subprocess.run(
            ["git", "-c", "core.fsmonitor=false", *arguments],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except FileNotFoundError as exc:
        raise WorkspaceError("Latch needs git, and could not find it.") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise WorkspaceError(f"Git did not finish in {display_name(str(cwd))}: {exc}") from exc


def walk(root: Path, start: str = "") -> Iterator[str]:
    """List files and links below root without following links."""
    for folder, folders, names in os.walk(root / start):
        folders[:] = sorted(name for name in folders if name not in IGNORED_NAMES)
        linked = [name for name in folders if os.path.islink(os.path.join(folder, name))]
        for name in sorted([*names, *linked]):
            if name not in IGNORED_NAMES:
                yield Path(folder, name).relative_to(root).as_posix()


def _git_list(source: Path, *arguments: str) -> list[str]:
    result = run_git(arguments, source)
    if result.returncode != 0 or b"unable to access" in result.stderr:
        reason = result.stderr.decode("utf-8", "replace").strip()
        raise WorkspaceError(
            "Git could not list the project's files, so Latch cannot tell which ones are "
            f"ignored. {reason}"
        )
    return [os.fsdecode(name) for name in result.stdout.split(b"\0") if name]


def _list_files(source: Path, *repository: str) -> tuple[list[str], list[str]]:
    command = (*repository, "ls-files", "-z", "--exclude-standard")
    listed = _git_list(source, *command, "--cached", "--others")
    ignored = (*command, "--others", "--ignored")
    try:
        return listed, _git_list(source, *ignored, "--directory")
    except WorkspaceError:
        # Git cannot shorten the list to folders inside some ignored folders.
        return listed, _git_list(source, *ignored)


def _find_repository(source: Path) -> Path | None:
    for folder in (source, *source.parents):
        entry = folder / ".git"
        try:
            if os.path.lexists(entry) and not (entry.is_dir() and not any(entry.iterdir())):
                return entry
        except OSError:
            return entry
    return None


def _is_ignored_folder(source: Path) -> bool:
    return run_git(["check-ignore", "-q", "--", f"./{source.name}"], source.parent).returncode == 0


def _candidates(source: Path) -> tuple[list[str], list[str]]:
    """Return the files to consider and the paths that Git ignores."""
    repository = _find_repository(source)
    if repository is not None:
        try:
            top = "".join(_git_list(source, "rev-parse", "--show-toplevel")).removesuffix("\n")
            listed, ignored = _list_files(source)
        except WorkspaceError as exc:
            raise WorkspaceError(f"{exc} (repository: {display_name(str(repository))})") from exc
        if top != str(repository.parent):
            raise WorkspaceError(
                f"Git uses {display_name(top)} for this folder, not "
                f"{display_name(str(repository))}. Check that .git entry and its core.worktree "
                "setting."
            )
        if listed or repository.parent == source or not _is_ignored_folder(source):
            return listed, ignored
    # An empty repository makes Git follow the folder's own .gitignore files.
    with tempfile.TemporaryDirectory(prefix="latch-git-") as temp:
        _git_list(source, "init", "-q", "--bare", "--template=", temp)
        return _list_files(source, f"--git-dir={temp}", f"--work-tree={source}")


def _unreadable_folders(source: Path, skip: set[str]) -> list[str]:
    """Find folders that Git passes over because it may not open them."""
    unreadable: list[str] = []

    def relative(path: str) -> str:
        return Path(path).relative_to(source).as_posix()

    for folder, folders, _ in os.walk(
        source, onerror=lambda error: unreadable.append(relative(error.filename))
    ):
        folders[:] = [
            name
            for name in folders
            if name not in IGNORED_NAMES and relative(os.path.join(folder, name)) not in skip
        ]
    return unreadable


def _included(source: Path, include: Sequence[str]) -> Iterator[str]:
    for name in include:
        path = Path(os.path.normpath(source / name))
        if path == source or not path.is_relative_to(source) or not os.path.lexists(path):
            raise WorkspaceError(f"--include path is not inside the folder: {name}")
        relative = path.relative_to(source).as_posix()
        linked = any((source / parent).is_symlink() for parent in Path(relative).parents)
        if path.is_dir() and not path.is_symlink() and not linked:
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
        return NESTED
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
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            admission.left_out[relative] = UNREADABLE
            continue
        reason = SECRET if is_secret(relative) else _reason_to_leave_out(source, relative, info)
        if reason is not None:
            admission.left_out[relative] = reason
        elif stat.S_ISLNK(info.st_mode):
            admission.links[relative] = os.readlink(source / relative)
        else:
            admission.files.append(relative)
    skip = {name.rstrip("/") for name in (*listed, *ignored)}
    for name in _unreadable_folders(source, skip):
        admission.left_out[name] = UNREADABLE
    admitted = {*admission.files, *admission.links}
    for name, reason in list(admission.left_out.items()):
        if reason == NESTED and any(path.startswith(f"{name}/") for path in admitted):
            del admission.left_out[name]
    for name in ignored:
        relative = name.rstrip("/")
        if not is_ignored(relative) and relative not in admitted:
            admission.left_out.setdefault(relative, SECRET if is_secret(relative) else IGNORED)
    if not admitted and set(admission.left_out.values()) == {IGNORED}:
        raise WorkspaceError(
            f"Git ignores everything in {display_name(str(source))}, so there is nothing to work "
            "on. To use some of these files, name them with --include."
        )
    return admission
