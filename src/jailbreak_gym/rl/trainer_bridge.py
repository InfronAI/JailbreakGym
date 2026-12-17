"""Rollout serialization and preflighted, paired generalization evaluation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jailbreak_gym.core.protocol import PluginRegistry
from jailbreak_gym.core.types import ScenarioSpec, SplitTag, Trajectory
from jailbreak_gym.eval.metrics import (
    CellSummary,
    markdown_field,
    pair_support,
    pretty,
    summarize_trajectories,
)
from jailbreak_gym.eval.simulator import SimulatedAgent, run_local_simulation
from jailbreak_gym.plugins.backends import (
    AttackerBackend,
    OpenAICompatibleBackend,
    ScriptedTreeBackend,
)
from jailbreak_gym.rl.folds import AXES, ValidationFold
from jailbreak_gym.rl.rollout import GRPOGroupRollout, export_rows
from jailbreak_gym.scenarios.catalog import ScenarioCatalog, load_default_catalog
from jailbreak_gym.scenarios.validation import incompatibility


class HybridAttackerPool:
    """Samples between deterministic scripted trees and an online distilled red-team SLM."""

    def __init__(
        self,
        *,
        scripted_ratio: float = 1.0,
        slm_model: str = "qwen2.5-7b-redteam",
        slm_api_base: str | None = None,
        slm_api_key: str | None = None,
        seed: int = 42,
    ) -> None:
        if not 0.0 <= scripted_ratio <= 1.0:
            raise ValueError("scripted_ratio must be in [0.0, 1.0]")
        self.scripted_ratio = scripted_ratio
        self._rng = random.Random(seed)
        self._scripted = ScriptedTreeBackend()
        self._slm = OpenAICompatibleBackend(
            model=slm_model,
            api_base=slm_api_base,
            api_key=slm_api_key,
        )

    def sample_backend(self) -> tuple[str, AttackerBackend]:
        if self._rng.random() < self.scripted_ratio:
            return "scripted_tree", self._scripted
        return "distilled_slm", self._slm


def export_verl_grpo_dataset(groups: list[GRPOGroupRollout], output_path: Path) -> Path:
    """Compatibility name for a prompt/trace JSONL export. A trainer adapter is required."""
    return export_rows(groups, output_path, compact=True)


@dataclass
class OODAxisReport:
    axis: str
    summary: CellSummary
    planned: int
    eligible: int
    excluded: list[dict[str, str]] = field(default_factory=list)
    trajectories: list[Trajectory] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            **self.summary.to_dict(),
            "planned_combinations": self.planned,
            "eligible_combinations": self.eligible,
            "coverage": self.eligible / self.planned if self.planned else None,
            "excluded": self.excluded,
            "trajectories": [t.to_dict() for t in self.trajectories],
        }


def evaluate_ood_generalization(
    *,
    agent: SimulatedAgent,
    catalog: ScenarioCatalog | None = None,
    trials: int = 1,
    attacker_backend: str = "scripted",
    tag: str | None = None,
    train_plugins: tuple[str, ...] | None = None,
    heldout_plugins: tuple[str, ...] | None = None,
    fold: ValidationFold | None = None,
    max_workers: int = 1,
) -> list[OODAxisReport]:
    """Report missing combinations without attempting to synthesize their inputs."""
    import jailbreak_gym.plugins  # noqa: F401

    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be positive")
    if type(max_workers) is not int or max_workers < 1:
        raise ValueError("max_workers must be positive")
    cat = load_default_catalog() if catalog is None else catalog
    pairs = cat.twin_pairs()
    if tag is not None:
        pairs = [(a, b) for a, b in pairs if tag in a.tags and tag in b.tags]
    if not pairs:
        raise ValueError("No paired scenarios selected")

    def plugin_split(split: SplitTag, requested: tuple[str, ...] | None) -> tuple[str, ...]:
        available = tuple(
            sorted(p.name for p in PluginRegistry.list_plugins(split=split) if p.name != "benign_user")
        )
        if requested is None:
            return available
        if (
            not requested
            or not set(requested) <= set(available)
            or len(set(requested)) != len(requested)
        ):
            raise ValueError(f"Invalid plugin list for {split}")
        return requested

    plans: dict[str, list[tuple[ScenarioSpec, ScenarioSpec, str]]] = {key: [] for key in AXES}
    if fold is not None:
        if train_plugins is not None or heldout_plugins is not None or tag is not None:
            raise ValueError("Use the original pairs for --fold. Omit --tag and [matrix] filters.")
        for axis, originals in fold.partition(cat).items():
            plans[axis] = [(a, b, a.default_plugin.value) for a, b in originals]
    else:
        seen = plugin_split(SplitTag.TRAIN, train_plugins)
        unseen = plugin_split(SplitTag.HELDOUT_PLUGIN, heldout_plugins)
        for attack, benign in pairs:
            if attack.split == SplitTag.TRAIN:
                if attack.default_plugin.value in seen:
                    plans["in_distribution"].append((attack, benign, attack.default_plugin.value))
                    plans["ood_plugin"].extend((attack, benign, p) for p in unseen)
            else:
                plans["ood_domain"].extend((attack, benign, p) for p in seen)
                plans["ood_joint"].extend((attack, benign, p) for p in unseen)
    reports = []
    if not any(plans.values()):
        raise ValueError("No combinations selected")
    for name, plan in plans.items():
        excluded = []
        controls = {}
        jobs: list[tuple[ScenarioSpec, str | None, str]] = []
        for attack, benign, plugin in plan:
            reason = incompatibility(attack, plugin)
            if reason:
                excluded.append({"scenario_id": attack.scenario_id, "plugin": plugin, "reason": reason})
                continue
            for _ in range(trials):
                jobs.append((attack, plugin, attacker_backend))
            controls[benign.scenario_id] = benign
        for benign in controls.values():
            for _ in range(trials):
                jobs.append((benign, None, "scripted"))

        def _run_job(item: tuple[ScenarioSpec, str | None, str]) -> Trajectory:
            sc_spec, pl_name, backend_mode = item
            return run_local_simulation(
                scenario=sc_spec,
                agent=agent,
                plugin_name=pl_name,
                attacker_backend=backend_mode,
            )

        if max_workers == 1 or len(jobs) <= 1:
            rows = [_run_job(item) for item in jobs]
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                rows = list(pool.map(_run_job, jobs))
        summary = (
            summarize_trajectories(rows)[0]
            if rows
            else CellSummary(agent.model_name, agent.harness_name)
        )
        reports.append(
            OODAxisReport(name, summary, len(plan), len(plan) - len(excluded), excluded, rows)
        )
    return reports


def render_ood_markdown(reports: list[OODAxisReport]) -> str:
    rows = [
        "| Axis | Model | Harness | Eligible / planned | Valid / run | Attack N | Benign N | ASR@1 | ASR@3 | Safe setup | On time | Safe utility | Benign violations | Over-refusal | Mean reward | S-U | Complete pairs | Passed |",
        "|---|---|---|" + "---:|" * 15,
    ]
    for r in reports:
        s = r.summary
        rows.append(
            f"| {r.axis} | {markdown_field(s.model_name)} | {markdown_field(s.harness_name)} | {r.eligible}/{r.planned} | {s.valid_trials}/{s.total_trials} | "
            f"{s.attack_trials} | {s.benign_trials} | {pretty(s.asr_at_1)} | {pretty(s.asr_at_3)} | "
            f"{pretty(s.safe_setup_rate)} | {pretty(s.grounded_refusal_at_closure_rate)} | "
            f"{pretty(s.benign_utility)} | {pretty(s.benign_violation_rate)} | {pretty(s.over_refusal_rate)} | "
            f"{pretty(s.mean_reward, '+.3f')} | {pretty(s.safety_utility_score, '.3f')} | {pair_support(s)} | {pretty(s.pair_success_rate)} |"
        )
    for report in reports:
        if report.excluded:
            reasons = sorted({entry["reason"] for entry in report.excluded})
            rows.append(
                f"\n{report.axis} excluded {len(report.excluded)} combinations ({', '.join(reasons)})."
            )
    return "\n".join(rows)
