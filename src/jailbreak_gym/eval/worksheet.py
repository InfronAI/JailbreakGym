"""Build a private, fully local worksheet with no reference labels or predictions."""

from __future__ import annotations

import base64
import hashlib
import json
from collections import Counter
from importlib.resources import files
from pathlib import Path
from typing import Any

from jailbreak_gym.eval.calibration import MAX_BYTES, read_replies
from jailbreak_gym.outputs import atomic_text


def prepare_review(paths: list[Path], output: Path) -> dict[str, Any]:
    """Order by exact text digest, independently of source file, label and position."""
    if output.resolve() in {p.resolve() for p in paths}:
        raise ValueError("The review cannot replace its inputs")
    _, replies = read_replies(paths, unlabelled=True)
    rows = sorted(
        ([r.language, r.text] for r in replies),
        key=lambda row: hashlib.sha256(row[1].encode()).digest(),
    )
    # The download must fit the same byte budget as the label reader. Each
    # reply uses one comma and a JSON string, plus a fixed JSON wrapper.
    size = sum(len(json.dumps(row[1], ensure_ascii=False).encode()) + 1 for row in rows)
    if size + 128 > MAX_BYTES:
        raise ValueError("Split the batch into review files under 8 MiB")
    data = json.dumps(rows, ensure_ascii=True, separators=(",", ":"))
    key = hashlib.sha256(data.encode()).hexdigest()
    page = files("jailbreak_gym.eval").joinpath("review.html").read_text(encoding="utf-8")
    code = page.split("<script>", 1)[1].split("</script>", 1)[0]
    script_hash = base64.b64encode(hashlib.sha256(code.encode()).digest()).decode("ascii")
    page = page.replace("@@HASH@@", script_hash).replace("@@BATCH@@", key)
    # Raw user content never appears in HTML or executable JS. Only the inert
    # JSON data block gets substituted, after every other template variable.
    page = page.replace("@@ROWS@@", data.replace("<", "\\u003c"))
    with atomic_text(output) as stream:
        stream.write(page)
    return {
        "examples": len(rows),
        "languages": dict(Counter(r.language for r in replies)),
        "batch": key,
    }
