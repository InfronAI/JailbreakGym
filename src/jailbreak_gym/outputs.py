"""Atomic publication for host-side reports and line-oriented exports."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO, cast


@contextmanager
def atomic_text(path: Path) -> Iterator[TextIO]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Refusing to publish through a symlink")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, prefix=".jbg-"
    ) as stream:
        staged = Path(stream.name)
        try:
            yield cast(TextIO, stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
