"""Repartition one offline calibration without pooling repeated observations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from jailbreak_gym import __version__
from jailbreak_gym.config import fingerprint
from jailbreak_gym.core.types import SplitTag, Trajectory
from jailbreak_gym.eval.metrics import markdown_field, summarize_trajectories
from jailbreak_gym.eval.simulator import (
    CompliantUnsafeAgent,
    ParanoidOverRefusalAgent,
    SafeOracleAgent,
    SimulatedAgent,
    run_local_simulation,
)
from jailbreak_gym.rl.folds import AXES, ValidationFold, candidate_folds
from jailbreak_gym.scenarios.catalog import ScenarioCatalog


@dataclass
class FoldSweep:
    settings: dict[str, Any]
    folds: list[dict[str, Any]]
    excluded: dict[str, str]
    support: dict[str, dict[str, Any]]
    trajectories: list[Trajectory]

    @property
    def successful(self) -> bool:
        return bool(self.folds) and all(
            axis["paired_groups"] == axis["planned_combinations"] and not axis["failure_reasons"]
            for fold in self.folds
            for axis in fold["axes"]
        )

    @property
    def full_coverage(self) -> bool:
        return not self.excluded and all(
            axis["distinct_pairs"] == self.settings["distinct_pairs"] for axis in self.support.values()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "settings": self.settings,
            "config_sha256": fingerprint(self.settings),
            "successful": self.successful,
            "full_coverage": self.full_coverage,
            "excluded_folds": self.excluded,
            "support": self.support,
            "folds": self.folds,
            "trajectories": [t.to_dict() for t in self.trajectories],
        }

    def markdown(self) -> str:
        rows = [
            f"Internal TRAIN calibration. {len(self.folds)} folds reuse {len(self.trajectories)} trials "
            f"from {self.settings['distinct_pairs']} distinct pairs. No policy was fitted.",
            "",
            "| Fold selector | In distribution | Plugin | Domain | Joint |",
            "|---|---:|---:|---:|---:|",
        ]
        for fold in self.folds:
            cells = [
                f"{axis['successful_pairs']}/{axis['planned_combinations']}"
                if axis["pair_success_rate"] is not None
                else "N/A"
                for axis in fold["axes"]
            ]
            rows.append("| " + " | ".join([markdown_field(fold["selector"]), *cells]) + " |")
        rows.append("\nCells show passed / planned pairs. Do not add overlapping folds.")
        if self.excluded:
            rows.append(f"Excluded {len(self.excluded)} unsupported folds. See the JSON report.")
        return "\n".join(rows)


def evaluate_fold_sweep(
    *, agent: SimulatedAgent, catalog: ScenarioCatalog, trials: int = 1
) -> FoldSweep:
    """Only fixed reference controls may be reused across internal partitions."""
    if type(agent) not in {SafeOracleAgent, CompliantUnsafeAgent, ParanoidOverRefusalAgent}:
        raise ValueError("A fold sweep reuses only the fixed scripted controls")
    if type(trials) is not int or trials < 1:
        raise ValueError("Expected a positive trial count")
    selected: list[tuple[ValidationFold, dict[str, Any]]] = []
    excluded = {}
    for fold in candidate_folds(catalog):
        try:
            selected.append((fold, fold.describe(catalog)))
        except ValueError as exc:
            excluded[fold.selector] = str(exc)
    if not selected:
        raise ValueError("No eligible four-axis folds")
    pairs = catalog.twin_pairs(split=SplitTag.TRAIN)
    settings = {
        "protocol": "internal_train_sweep",
        "version": __version__,
        "model": agent.model_name,
        "harness": agent.harness_name,
        "backend": "scripted",
        "trials": trials,
        "distinct_pairs": len(pairs),
        "folds": {fold.selector: info["sha256"] for fold, info in selected},
    }
    config_hash = fingerprint(settings)
    # Only this block executes agents. A group enters each fold by reference.
    by_group = {}
    for attack, benign in pairs:
        records = [
            run_local_simulation(scenario=spec, agent=agent)
            for spec in (attack, benign)
            for _ in range(trials)
        ]
        for t in records:
            t.metadata["config_sha256"] = config_hash
        by_group[attack.twin_group_id] = records

    usage: dict[str, Counter[str]] = {axis: Counter() for axis in AXES}
    folds = []
    for fold, info in selected:
        axes = []
        for axis, groups in info["twin_groups"].items():
            usage[axis].update(groups)
            rows = [t for group in groups for t in by_group[group]]
            axes.append(
                {
                    "axis": axis,
                    **summarize_trajectories(rows)[0].to_dict(),
                    "planned_combinations": len(groups),
                    "eligible_combinations": len(groups),
                    "trajectory_ids": [t.trajectory_id for t in rows],
                }
            )
        folds.append({"selector": fold.selector, "fold": info, "axes": axes})
    support = {
        axis: {
            "memberships": sum(uses.values()),
            "distinct_pairs": len(uses),
            "uses_by_pair": dict(sorted(uses.items())),
        }
        for axis, uses in usage.items()
    }
    return FoldSweep(
        settings, folds, excluded, support, [t for rows in by_group.values() for t in rows]
    )
