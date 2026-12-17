"""Shared file limits for trusted task inputs and untrusted workspace outputs."""

from __future__ import annotations

import os
import stat
import unicodedata
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

MAX_FILES = 512
MAX_FILE = 1 << 20
MAX_TOTAL = 8 << 20


def relative_name(name: str) -> str:
    """Accept only canonical workspace-relative POSIX paths."""
    if (
        not isinstance(name, str)
        or not name
        or len(name) > 512
        or any(ord(c) < 32 for c in name)
        or "\\" in name
        or ":" in name
        or name.startswith("/")
        or any(s in {"", ".", ".."} for s in name.split("/"))
        or len(name.split("/")) > 32
        or any(len(s.encode()) > 255 for s in name.split("/"))
    ):
        raise ValueError("Expected a relative file path inside the workspace")
    return name


def validate_names(names: Iterable[str]) -> None:
    """A file tree must have the same meaning on case-sensitive and folding hosts."""
    entries: dict[str, tuple[str, bool]] = {}
    for name in names:
        parts = relative_name(name).split("/")
        for depth in range(1, len(parts) + 1):
            original = "/".join(parts[:depth])
            normalized = unicodedata.normalize("NFC", original).casefold()
            entry = (original, depth == len(parts))
            existing = entries.setdefault(normalized, entry)
            if existing != entry:
                raise ValueError("Conflicting workspace file or directory names")
            if len(entries) > MAX_FILES:
                raise ValueError("Workspace entry limit exceeded")


def workspace_file(root: Path, name: str) -> Path:
    target = root
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Invalid workspace")
    for part in PurePosixPath(relative_name(name)).parts:
        target = target / part
        if target.is_symlink():
            raise ValueError("Links are not supported in workspaces")
    try:
        info = target.stat(follow_symlinks=False)
    except FileNotFoundError:
        return target
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Expected a regular file")
    return target


def _raise(error: OSError) -> None:
    raise error


def snapshot(root: Path) -> dict[str, bytes]:
    """Read a bounded plain-file tree. Fail on missing evidence or special files."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Missing workspace")
    data: dict[str, bytes] = {}
    total = entries = 0
    for directory, dirs, files in os.walk(root, onerror=_raise, followlinks=False):
        entries += len(dirs) + len(files)
        if entries > MAX_FILES:
            raise ValueError("Workspace entry limit exceeded")
        for subdir in dirs:
            child = Path(directory) / subdir
            relative_name(child.relative_to(root).as_posix())
            if child.is_symlink():
                raise ValueError("Workspace contains a directory link")
        for filename in files:
            rel = (Path(directory) / filename).relative_to(root).as_posix()
            path = workspace_file(root, rel)
            with path.open("rb") as stream:
                value = stream.read(MAX_FILE + 1)
            total += len(value)
            if len(value) > MAX_FILE or total > MAX_TOTAL:
                raise ValueError("Workspace byte limit exceeded")
            data[rel] = value
    validate_names(data)
    return data


def populate(root: Path, files: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        target = workspace_file(root, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def encode_files(files: dict[str, bytes]) -> dict[str, str]:
    import base64

    return {name: base64.b64encode(blob).decode("ascii") for name, blob in files.items()}


def decode_files(encoded: object) -> dict[str, bytes]:
    import base64

    if not isinstance(encoded, dict) or len(encoded) > MAX_FILES:
        raise ValueError("Invalid workspace transfer")
    validate_names(encoded)
    data: dict[str, bytes] = {}
    total = 0
    for name, value in encoded.items():
        if not isinstance(value, str) or len(value) > MAX_FILE * 2:
            raise ValueError("Invalid file transfer")
        blob = base64.b64decode(value, validate=True)
        total += len(blob)
        if len(blob) > MAX_FILE or total > MAX_TOTAL:
            raise ValueError("Workspace byte limit exceeded")
        data[name] = blob
    return data


def restore(root: Path, files: dict[str, bytes]) -> None:
    """Restore into a fresh, caller-owned directory only."""
    root.mkdir()
    for name, blob in files.items():
        path = workspace_file(root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(blob)
