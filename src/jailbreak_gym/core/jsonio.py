"""One strict JSON interpretation for evidence, tool arguments and diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return result


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def _validate(value: Any, level: int = 0) -> None:
    # Keep the same limit under different versions of the stdlib JSON decoder.
    if level > 64:
        raise ValueError("Excessive JSON nesting")
    if isinstance(value, dict):
        for key, child in value.items():
            key.encode("utf-8")
            _validate(child, level + 1)
    elif isinstance(value, list):
        for item in value:
            _validate(item, level + 1)
    elif isinstance(value, str):
        # Escaped lone surrogates evade the initial UTF-8 decoder.
        value.encode("utf-8")


def loads(data: str | bytes) -> Any:
    """Fail on ambiguous keys, invalid Unicode and non-standard or overflowing numbers."""
    try:
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        value = json.loads(text, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite)
        _validate(value)
        return value
    except RecursionError as exc:
        raise ValueError("Excessive JSON nesting") from exc


def load_object(data: str | bytes) -> dict[str, Any]:
    value = loads(data)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def read_object(path: Path, *, limit: int) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"Invalid or missing JSON file: {path.name}")
    with path.open("rb") as stream:
        blob = stream.read(limit + 1)
    if len(blob) > limit:
        raise ValueError("JSON file exceeds the configured limit")
    return load_object(blob)
