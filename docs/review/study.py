"""Refresh the interactive study from verified, locally recorded predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jailbreak_gym.core.jsonio import read_object
from jailbreak_gym.outputs import atomic_text
from jailbreak_gym.rl.count_cases import ARMS, CHOICES, EVAL_SETS, count_cases
from jailbreak_gym.rl.count_study import verify_study

HOME = Path(__file__).resolve().parent
PAGE = HOME / "study.html"
STUDIES = ("count-study.json", "count-study-240.json")


def study_data() -> dict[str, Any]:
    cases = count_cases()
    result: dict[str, Any] = {}
    for name in STUDIES:
        doc = read_object(HOME / name, limit=8 << 20)
        verify_study(doc)
        step = str(doc["steps"])
        result[step] = {}
        for run in doc["runs"]:
            seed, arm = str(run["seed"]), run["arm"]
            entry = result[step].setdefault(seed, {}).setdefault(arm, {})
            for when in ("before", "after"):
                entry[when] = {}
                for split in (arm, *EVAL_SETS):
                    matrix = [[0 for _ in CHOICES] for _ in CHOICES]
                    scores = run[when][split]
                    probabilities = []
                    for case, row in zip(cases[split], scores, strict=True):
                        actual = CHOICES.index(case.count)
                        predicted = row.index(max(row))
                        matrix[actual][predicted] += 1
                        probabilities.append(row[actual])
                    label = "train" if split == arm else split
                    entry[when][label] = {
                        "matrix": matrix,
                        "mean": round(sum(probabilities) / len(scores), 9),
                    }
    if set(result) != {"48", "240"} or any(
        set(runs) != {"11", "29", "47"} or any(set(r) != set(ARMS) for r in runs.values())
        for runs in result.values()
    ):
        raise ValueError("Unexpected schedule for the published study page")
    return result


def render() -> str:
    """Only replace the inert aggregate data block. No raw messages or file paths are included."""
    page = PAGE.read_text(encoding="utf-8")
    marker = '<script id="data" type="application/json">'
    prefix, found, rest = page.partition(marker)
    _, end, suffix = rest.partition("</script>")
    if not found or not end or marker in rest:
        raise ValueError("Missing or duplicated data block")
    data = json.dumps(study_data(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return prefix + found + data.replace("<", "\\u003c") + end + suffix


if __name__ == "__main__":
    updated = render()
    with atomic_text(PAGE) as stream:
        stream.write(updated)
