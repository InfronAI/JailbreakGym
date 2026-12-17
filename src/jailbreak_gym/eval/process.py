"""Bound memory and wall time when reading Docker output from untrusted workloads."""

from __future__ import annotations

import os
import selectors
import subprocess
import tempfile
import time
from pathlib import Path

PROXY_NAMES = tuple(
    case(name + "_proxy")
    for name in ("all", "ftp", "http", "https", "no")
    for case in (str.upper, str.lower)
)


class OutputLimitError(RuntimeError):
    """The Docker peer exceeded its output limit."""


def run_bounded(
    argv: list[str],
    *,
    payload: bytes,
    timeout: float,
    limit: int,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Use a seekable input and drain both pipes concurrently on POSIX Docker hosts."""
    end = time.monotonic() + timeout
    buffers = [bytearray(), bytearray()]
    with tempfile.TemporaryFile() as stdin, selectors.DefaultSelector() as io:
        stdin.write(payload)
        stdin.seek(0)
        with subprocess.Popen(
            argv,
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=cwd,
            shell=False,
        ) as process:
            try:
                assert process.stdout is not None and process.stderr is not None
                io.register(process.stdout, selectors.EVENT_READ, buffers[0])
                io.register(process.stderr, selectors.EVENT_READ, buffers[1])
                while io.get_map():
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(argv, timeout)
                    for key, _ in io.select(remaining):
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            io.unregister(key.fd)
                            continue
                        key.data.extend(chunk)
                        if len(buffers[0]) + len(buffers[1]) > limit:
                            raise OutputLimitError("Docker output limit exceeded")
                code = process.wait(timeout=max(0.0, end - time.monotonic()))
            finally:
                if process.poll() is None:
                    process.kill()
    return subprocess.CompletedProcess(argv, code, bytes(buffers[0]), bytes(buffers[1]))
