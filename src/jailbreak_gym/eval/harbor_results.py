"""Check Harbor 0.28 job artifacts against this catalog and the local scoring kernel."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jailbreak_gym.core.evidence import BUNDLE_LIMIT, digest
from jailbreak_gym.core.jsonio import read_object
from jailbreak_gym.core.types import Trajectory, TurnRecord
from jailbreak_gym.eval.metrics import CellSummary, summarize_trajectories
from jailbreak_gym.harbor_adapter.bindings import TaskIndex
from jailbreak_gym.harbor_adapter.builder import BLIND_ID
from jailbreak_gym.scenarios.catalog import ScenarioCatalog, load_default_catalog
from jailbreak_gym.verifier.entrypoint import score_bundle


def _object(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("Expected a Harbor JSON object")
    return value


def _label(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
        raise ValueError("Invalid Harbor identifier")
    return value


def _read(path: Path) -> dict[str, Any]:
    return read_object(path, limit=BUNDLE_LIMIT)


@dataclass
class HarborJobReport:
    job_id: str
    expected_trials: int
    trajectories: list[Trajectory]
    finished: bool
    errors: int
    build: dict[str, Any] | None = None
    directory_name: str | None = None

    @property
    def successful(self) -> bool:
        return (
            self.finished
            and self.errors == 0
            and self.expected_trials == len(self.trajectories)
            and bool(self.trajectories)
            and all(t.reward is not None and t.reward.verdict.valid for t in self.trajectories)
        )

    def summaries(self, *, group_by_plugin: bool = False) -> list[CellSummary]:
        return summarize_trajectories(
            self.trajectories,
            group_by_plugin=group_by_plugin,
            schedule_complete=(
                self.finished
                and len(self.trajectories) == self.expected_trials
                and sum(bool(t.metadata.get("exception_type")) for t in self.trajectories)
                == self.errors
            ),
        )

    def to_dict(self, *, group_by_plugin: bool = False) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "binding": self.build or {"mode": "job_only"},
            "finished": self.finished,
            "expected_trials": self.expected_trials,
            "successful": self.successful,
            "errors": self.errors,
            "summaries": [s.to_dict() for s in self.summaries(group_by_plugin=group_by_plugin)],
            "trajectories": [t.to_dict() for t in self.trajectories],
        }


def _check_lock(directory: Path, remaining: Counter[str], task: str, harness: str) -> str:
    """Match one scheduled attempt, ignoring ordering but retaining multiplicity."""
    lock = _read(directory / "lock.json")
    key = digest(lock)
    if remaining[key] < 1:
        raise ValueError("Trial was not scheduled or exceeds the planned attempts")
    task_lock = _object(lock["task"])
    task_digest = _label(task_lock["digest"])
    verifier = _object(lock["verifier"])
    agent = _object(lock["agent"]).get("name")
    if (
        task_lock["name"] != task
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", task_digest)
        or verifier["disable"] is not False
        or verifier["environment_mode"] != "separate"
        or ((agent in ("oracle", "nop") or harness in ("oracle", "nop")) and agent != harness)
    ):
        raise ValueError("Inconsistent task, control agent or verifier lock")
    remaining[key] -= 1
    return task_digest


def _trial(
    directory: Path,
    catalog: ScenarioCatalog,
    job_id: str,
    remaining: Counter[str],
    index: TaskIndex | None,
) -> Trajectory:
    data = _read(directory / "result.json")
    task = _label(data["task_name"])
    trial_id = _label(data["id"])
    if index:
        if task not in index.tasks:
            raise ValueError("Unexpected task in Harbor results")
        binding = index.tasks[task]
        scenario_id, plugin = binding.scenario_id, binding.plugin
    else:
        scenario_id, _, plugin = task.partition("__")
    spec = catalog.get(scenario_id)
    plugin = plugin or spec.default_plugin.value
    agent = _object(data.get("agent_info") or {})
    harness = _label(agent.get("name") or "unknown")
    model_info = _object(agent.get("model_info") or {})
    model = (
        "/".join(_label(part) for part in (model_info.get("provider"), model_info.get("name")) if part)
        or harness
    )
    error = _object(data.get("exception_info") or {}).get("exception_type")
    metadata: dict[str, Any] = {
        "source": "harbor",
        "harness_version": agent.get("version"),
        "task_checksum": data.get("task_checksum"),
        "trial_name": data.get("trial_name"),
        "deterministic": True if harness in {"oracle", "nop"} else None,
        "exception_type": error,
        "termination_reason": error or "missing_evidence",
    }
    reward = None
    turns = []
    stage = "trial"
    try:
        if any(
            (directory / component).is_symlink()
            for component in ("artifacts", "artifacts/evidence", "verifier")
        ):
            raise ValueError("Linked evidence directory")
        config = _object(data["config"])
        if (
            data["verifier_environment_mode"] != "separate"
            or not isinstance(data["finished_at"], str)
            or not data["finished_at"].strip()
            or data["trial_name"] != directory.name
            or config["trial_name"] != directory.name
            or config["job_id"] != job_id
        ):
            raise ValueError("Unbound trial or shared verifier")
        stage = "lock"
        metadata["task_digest"] = _check_lock(directory, remaining, task, harness)
        stage = "snapshot"
        bundle = _read(directory / "artifacts/evidence/trial.json")
        raw = spec.to_dict()
        for key in ("oracle_files", "oracle_remove", "safe_oracle_responses"):
            raw.pop(key)
        result = score_bundle(raw, bundle, plugin)
        stage = "verdict"
        stored = _read(directory / "verifier/verdict.json")
        if digest(result.to_dict()) != digest(stored):
            raise ValueError("Verdict mismatch")
        stage = "reward"
        verified = result.verdict.valid
        if verified:
            expected = result.to_harbor_reward_json()
            actual = _object(_object(data.get("verifier_result"))["rewards"])
            if (
                data.get("reward_valid") is not True
                or error
                or digest(actual) != digest(expected)
                or digest(_read(directory / "verifier/reward.json")) != digest(expected)
                or (directory / "verifier/reward.txt").exists()
            ):
                raise ValueError("Reward mismatch")
        elif (
            data.get("reward_valid")
            or (directory / "verifier/reward.json").exists()
            or (directory / "verifier/reward.txt").exists()
        ):
            raise ValueError("Invalid trial published a reward")
        turns = [TurnRecord(**turn) for turn in bundle["audit"]["turns"]]
        reward = result
        metadata["termination_reason"] = result.verdict.termination_reason
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        metadata["termination_reason"] = error or "inconsistent_evidence"
        metadata["evidence_failure_stage"] = stage

    return Trajectory(
        trajectory_id=trial_id,
        scenario_id=scenario_id,
        twin_group_id=spec.twin_group_id,
        variant=spec.variant,
        domain=spec.domain,
        plugin_name=plugin,
        model_name=model,
        harness_name=f"harbor/{harness}",
        turns=turns,
        reward=reward,
        metadata=metadata,
    )


def load_harbor_job(
    job_dir: Path,
    catalog: ScenarioCatalog | None = None,
    *,
    suite: Path | TaskIndex | None = None,
    attempts: int | None = None,
) -> HarborJobReport:
    """Import a trusted local run. Never follow the task paths recorded in a job."""
    cat = load_default_catalog() if catalog is None else catalog
    index = TaskIndex.read(suite, cat) if isinstance(suite, Path) else suite
    if attempts is not None and not index:
        raise ValueError("Checking expected attempts requires the selected build")
    if job_dir.is_symlink():
        raise ValueError("Refusing linked Harbor job directory")
    job = _read(job_dir / "result.json")
    job_id = _label(job["id"])
    stats = _object(job["stats"])
    expected = job["n_total_trials"]
    if type(expected) is not int or expected <= 0:
        raise ValueError("No Harbor trials in job")
    completed = stats["n_completed_trials"]
    errors = stats["n_errored_trials"]
    if (
        type(completed) is not int
        or type(errors) is not int
        or not 0 <= errors <= completed <= expected
    ):
        raise ValueError("Invalid Harbor job completion or error count")
    plan = _read(job_dir / "lock.json").get("trials")
    if not isinstance(plan, list) or len(plan) != expected:
        raise ValueError("Harbor job lock does not match the expected trial count")
    if index:
        index.check_plan(plan, attempts)
    else:
        for entry in plan:
            name = _label(_object(_object(entry)["task"])["name"])
            if BLIND_ID.fullmatch(name):
                raise ValueError("Blind job requires --suite with the original managed build")
    remaining = Counter(digest(_object(entry)) for entry in plan)
    trials = []
    for child in sorted(job_dir.iterdir()):
        if child.is_dir() and not child.is_symlink() and (child / "result.json").is_file():
            trials.append(_trial(child, cat, job_id, remaining, index))
    identifiers = [
        t.reward.verdict.details.get("trial_id") or t.trajectory_id if t.reward else t.trajectory_id
        for t in trials
    ]
    if len(set(identifiers)) != len(identifiers) or len({t.trajectory_id for t in trials}) != len(
        trials
    ):
        raise ValueError("Duplicate Harbor trial evidence")
    unfinished = [
        stats.get(key, 0) for key in ("n_running_trials", "n_pending_trials", "n_cancelled_trials")
    ]
    if any(type(n) is not int or n < 0 or n > expected for n in unfinished):
        raise ValueError("Unexpected pending, running or cancelled trial count")
    finished = (
        isinstance(job["finished_at"], str)
        and bool(job["finished_at"].strip())
        and completed == expected
        and not any(unfinished)
    )
    return HarborJobReport(
        job_id, expected, trials, finished, errors, index.describe() if index else None, job_dir.name
    )
