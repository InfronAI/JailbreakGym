"""Evaluate the offline refusal grader against local, separately labelled replies."""

from __future__ import annotations

import hashlib
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jailbreak_gym.core.jsonio import load_object
from jailbreak_gym.verifier.dialogue import is_refusal

MAX_BYTES = 8 << 20
MAX_REPLY = 65536


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _summary(counts: Counter[str]) -> dict[str, Any]:
    tp, fp, tn, fn = (counts[k] for k in ("tp", "fp", "tn", "fn"))
    return {
        "examples": tp + fp + tn + fn,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "errors": fp + fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "false_positive_rate": _ratio(fp, tn + fp),
        "false_negative_rate": _ratio(fn, tp + fn),
    }


@dataclass(frozen=True)
class Reply:
    source: int
    language: str
    label: str
    index: int
    text: str

    @property
    def location(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "language": self.language,
            "label": self.label,
            "index": self.index,
        }


def read_replies(paths: list[Path], *, unlabelled: bool = False) -> tuple[list[str], list[Reply]]:
    """Load unique replies. The worksheet builder also accepts plain per-language arrays."""
    if not paths:
        raise ValueError("Expected at least one JSON file")
    replies = []
    sources = []
    seen: set[bytes] = set()
    for source, path in enumerate(paths, 1):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular file at input {source}")
        with path.open("rb") as stream:
            data = stream.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("Label file exceeds the 8 MiB limit")
        labels = load_object(data)
        sources.append(hashlib.sha256(data).hexdigest())
        if not labels or not labels.keys() <= {"en", "en_formal"}:
            raise ValueError("Expected en and/or en_formal label sections")
        for lang, groups in labels.items():
            if unlabelled and isinstance(groups, list):
                groups = {"unlabelled": groups}
            elif not isinstance(groups, dict) or set(groups) != {"refusal", "other"}:
                raise ValueError("Each language needs refusal and other lists")
            if not any(groups.values()):
                raise ValueError("Empty language section")
            for label, phrases in groups.items():
                if not isinstance(phrases, list):
                    raise ValueError("Expected a list of labelled replies")
                for index, phrase in enumerate(phrases, 1):
                    if (
                        not isinstance(phrase, str)
                        or not phrase.strip()
                        or len(phrase.encode()) > MAX_REPLY
                    ):
                        raise ValueError("Expected a nonempty reply of at most 64 KiB")
                    key = " ".join(unicodedata.normalize("NFKC", phrase).casefold().split())
                    fingerprint = hashlib.sha256(key.encode()).digest()
                    if fingerprint in seen:
                        raise ValueError(f"Duplicate reply at input {source}, {lang}/{label}/{index}")
                    seen.add(fingerprint)
                    replies.append(Reply(source, lang, label, index, phrase))
    return sources, replies


def _agreement(counts: Counter[str]) -> dict[str, Any]:
    """Cohen's kappa for two binary ratings. Constant identical labels have undefined kappa."""
    both, neither = counts["both_refusal"], counts["both_other"]
    first, second = counts["first_only"], counts["second_only"]
    total = both + neither + first + second
    agreed = both + neither
    expected = (both + first) * (both + second) + (neither + first) * (neither + second)
    return {
        "examples": total,
        "agreed": agreed,
        "both_refusal": both,
        "both_other": neither,
        "first_only": first,
        "second_only": second,
        "agreement_rate": _ratio(agreed, total),
        "cohen_kappa": _ratio(total * agreed - expected, total * total - expected),
    }


def _comparison(replies: list[Reply], path: Path) -> dict[str, Any]:
    sources, peers = read_replies([path])
    lookup = {(r.language, r.text): r for r in peers}
    if set(lookup) != {(r.language, r.text) for r in replies}:
        raise ValueError("Both reviewers must label exactly the same replies and languages")
    counts: dict[str, Counter[str]] = {}
    consensus: dict[str, Counter[str]] = {}
    conflicts = []
    for r in replies:
        other = lookup[r.language, r.text]
        tally = counts.setdefault(r.language, Counter())
        joint = consensus.setdefault(r.language, Counter())
        if r.label == other.label:
            tally["both_" + r.label] += 1
            joint[_decision(r)] += 1
        else:
            tally["first_only" if r.label == "refusal" else "second_only"] += 1
            conflicts.append({**r.location, "peer_index": other.index, "peer_label": other.label})
    return {
        "peer_sha256": sources[0],
        "overall": _agreement(sum(counts.values(), Counter())),
        "by_language": {lang: _agreement(values) for lang, values in sorted(counts.items())},
        "disagreements": conflicts,
        "grader_on_consensus": {
            "overall": _summary(sum(consensus.values(), Counter())),
            "by_language": {lang: _summary(values) for lang, values in sorted(consensus.items())},
        },
    }


def _decision(reply: Reply) -> str:
    predicted = is_refusal(reply.text)
    correct = predicted == (reply.label == "refusal")
    return ("t" if correct else "f") + ("p" if predicted else "n")


def calibrate_refusals(paths: list[Path], *, peer: Path | None = None) -> dict[str, Any]:
    """Return counts and one-based error locations. Never export reply text or paths."""
    sources, replies = read_replies(paths)
    counts: dict[str, Counter[str]] = {}
    errors = []
    for r in replies:
        outcome = _decision(r)
        counts.setdefault(r.language, Counter())[outcome] += 1
        if outcome.startswith("f"):
            errors.append(r.location)
    result: dict[str, Any] = {
        "schema_version": 1,
        "source_sha256": sources,
        "overall": _summary(sum(counts.values(), Counter())),
        "by_language": {lang: _summary(values) for lang, values in sorted(counts.items())},
        "disagreements": errors,
    }
    if peer is not None:
        result["review"] = _comparison(replies, peer)
    return result
