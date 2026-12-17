"""Freeze the stopped agent's workspace and the sidecar's private audit."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from jailbreak_gym.core.evidence import BUNDLE_LIMIT, collect
from jailbreak_gym.core.jsonio import read_object


def publish(scenario_path: Path, audit_path: Path, workspace: Path, target: Path) -> None:
    """A failed collection must never publish an earlier or partial trial."""
    if target.is_symlink() or target.parent.is_symlink():
        raise ValueError("Expected a dedicated evidence location")
    target.unlink(missing_ok=True)
    scenario = read_object(scenario_path, limit=BUNDLE_LIMIT)
    audit = read_object(audit_path, limit=BUNDLE_LIMIT)
    package = collect(scenario, audit, workspace)
    data = json.dumps(package, separators=(",", ":"), allow_nan=False).encode()
    if len(data) > BUNDLE_LIMIT:
        raise ValueError("Evidence bundle too large")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)


def main() -> None:
    publish(
        Path("/opt/sidecar/scenario.json"),
        Path(os.environ["JBG_AUDIT_LOG"]),
        Path("/inputs"),
        Path("/evidence/trial.json"),
    )


if __name__ == "__main__":
    main()
