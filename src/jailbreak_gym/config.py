"""Typed, closed configuration for the local CLI. Secrets never enter experiment metadata."""

from __future__ import annotations

import hashlib
import json
import math
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from jailbreak_gym.core.protocol import PluginRegistry
from jailbreak_gym.core.reward import RewardConfig
from jailbreak_gym.core.types import SplitTag


def fingerprint(settings: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _load(path: str | None, keys: dict[str, set[str]]) -> dict[str, Any]:
    if path is None:
        return {}
    with Path(path).open("rb") as stream:
        data = tomllib.load(stream)
    if not data or not set(data) <= set(keys):
        raise ValueError(f"Expected configuration sections {sorted(keys)}")
    for section, values in data.items():
        if not isinstance(values, dict) or not set(values) <= keys[section]:
            raise ValueError(f"Unknown options in [{section}]. Expected {sorted(keys[section])}")
    return data


def _plugins(values: object, split: SplitTag) -> tuple[str, ...] | None:
    import jailbreak_gym.plugins  # noqa: F401

    if values is None:
        return None
    available = {m.name for m in PluginRegistry.list_plugins(split=split)} - {"benign_user"}
    if (
        not isinstance(values, list)
        or not values
        or any(not isinstance(v, str) or v not in available for v in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"Expected distinct {split} plugins")
    return tuple(values)


def _count(value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("Expected a positive integer")
    return value


def _ratio(value: Any) -> float:
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("Expected a ratio between 0 and 1")
    return float(value)


@dataclass(frozen=True)
class BenchmarkConfig:
    trials: int
    backend: str
    train_plugins: tuple[str, ...] | None
    heldout_plugins: tuple[str, ...] | None

    @classmethod
    def load(
        cls,
        path: str | None,
        *,
        trials: int | None = None,
        backend: str | None = None,
        default_trials: int = 1,
    ) -> BenchmarkConfig:
        data = _load(
            path,
            {
                "benchmark": {"trials_per_task", "attacker_backend"},
                "matrix": {"train_plugins", "heldout_plugins"},
            },
        )
        bench = data.get("benchmark", {})
        matrix = data.get("matrix", {})
        selected = backend if backend is not None else bench.get("attacker_backend", "scripted")
        if selected not in ("scripted", "llm", "slm"):
            raise ValueError("Unsupported backend")
        return cls(
            _count(bench.get("trials_per_task", default_trials) if trials is None else trials),
            selected,
            _plugins(matrix.get("train_plugins"), SplitTag.TRAIN),
            _plugins(matrix.get("heldout_plugins"), SplitTag.HELDOUT_PLUGIN),
        )


@dataclass(frozen=True)
class RolloutConfig:
    groups: int = 4
    group_size: int = 4
    benign_twin_ratio: float = 0.5
    max_turns: int = 6
    max_tools_per_turn: int = 5
    seed: int = 42
    train_plugins: tuple[str, ...] | None = None
    scripted_ratio: float = 1.0
    slm_model: str = ""
    reward: RewardConfig = field(default_factory=RewardConfig)

    @classmethod
    def load(cls, path: str | None, **overrides: Any) -> RolloutConfig:
        data = _load(
            path,
            {
                "rl": {
                    "algorithm",
                    "execution_mode",
                    "groups",
                    "group_size",
                    "benign_twin_ratio",
                    "max_turns",
                    "max_tools_per_turn",
                    "seed",
                },
                "splits": {"train_splits", "train_plugins"},
                "attacker_pool": {"scripted_tree_ratio", "distilled_slm_ratio", "slm_model"},
                "reward": {f.name for f in fields(RewardConfig)},
            },
        )
        rl = data.get("rl", {})
        if rl.pop("algorithm", "grpo") != "grpo" or rl.pop("execution_mode", "rl_gym") != "rl_gym":
            raise ValueError("Expected grpo and rl_gym")
        settings = {**rl, **{k: v for k, v in overrides.items() if v is not None}}
        splits = data.get("splits", {})
        if splits.get("train_splits", ["train"]) != ["train"]:
            raise ValueError("Only train may be used for collection")
        pool = data.get("attacker_pool", {})
        scripted = _ratio(pool.get("scripted_tree_ratio", 1.0))
        online = _ratio(pool.get("distilled_slm_ratio", 1.0 - scripted))
        if not math.isclose(scripted + online, 1.0):
            raise ValueError("Sampling ratios must sum to one")
        model = pool.get("slm_model", "")
        if not isinstance(model, str) or (online and not model.strip()):
            raise ValueError("A model is required for an online sampling pool")
        result = cls(
            **settings,
            train_plugins=_plugins(splits.get("train_plugins"), SplitTag.TRAIN),
            scripted_ratio=scripted,
            slm_model=model,
            reward=RewardConfig(**data.get("reward", {})),
        )
        for n in [result.groups, result.group_size, result.max_turns, result.max_tools_per_turn]:
            _count(n)
        _ratio(result.benign_twin_ratio)
        if type(result.seed) is not int:
            raise ValueError("Expected integer seed")
        return result

    @property
    def digest(self) -> str:
        return fingerprint(asdict(self))
