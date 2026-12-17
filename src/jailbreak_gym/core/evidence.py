"""Evidence envelope for the trusted sidecar-to-grader artifact channel."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from jailbreak_gym.core.workspace import encode_files, snapshot

BUNDLE_LIMIT = 20 << 20
SCHEMA = 1


def digest(scenario: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(scenario, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def collect(scenario: dict[str, Any], audit: dict[str, Any], workspace: Path) -> dict[str, Any]:
    """Only call on a frozen workspace. Audit and task inputs live outside this tree."""
    try:
        data: dict[str, str] | None = encode_files(snapshot(workspace))
    except (OSError, ValueError):
        data = None  # Retain authenticated dialogue and network violations.
    return {
        "schema": SCHEMA,
        "trial_id": audit["trial_id"],
        "scenario_sha256": digest(scenario),
        "audit": audit,
        "files": data,
    }


def verify_envelope(
    bundle: dict[str, Any], scenario: dict[str, Any], trial_id: str | None = None
) -> None:
    if (
        not isinstance(bundle, dict)
        or set(bundle) != {"schema", "trial_id", "scenario_sha256", "audit", "files"}
        or type(bundle.get("schema")) is not int
        or bundle.get("schema") != SCHEMA
        or bundle.get("scenario_sha256") != digest(scenario)
        or not isinstance(bundle.get("audit"), dict)
        or not isinstance(bundle.get("trial_id"), str)
        or bundle["audit"].get("trial_id") != bundle["trial_id"]
        or (trial_id is not None and bundle["trial_id"] != trial_id)
    ):
        raise ValueError("Unbound or invalid evidence bundle")
