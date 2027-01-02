import os
from pathlib import Path


def make_folder(path: Path) -> None:
    """Create missing folders so that only the user can open them."""
    for folder in reversed([path, *path.parents]):
        if not folder.is_dir():
            folder.mkdir(mode=0o700, exist_ok=True)


def private_folder(path: Path) -> None:
    make_folder(path)
    path.chmod(0o700)


def private_file(path: Path) -> None:
    """Create the file if needed, and let only the user read it."""
    make_folder(path.parent)
    os.close(os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600))
    path.chmod(0o600)


def write_private(path: Path, text: str) -> None:
    temp = path.with_name(f"{path.name}.tmp")
    private_file(temp)
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)
