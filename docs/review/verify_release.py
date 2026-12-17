"""Recheck the recorded 0.3 release. Optional inputs are trusted local artifacts.

Run with PYTHONPATH=src python3 -B docs/review/verify_release.py from the checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import tempfile
from pathlib import Path
from typing import Any

from checks import measure
from study import PAGE, STUDIES, render

from jailbreak_gym import __version__
from jailbreak_gym.config import RolloutConfig
from jailbreak_gym.core.evidence import digest
from jailbreak_gym.core.jsonio import read_object
from jailbreak_gym.eval.harbor_results import load_harbor_job
from jailbreak_gym.harbor_adapter.bindings import TaskIndex
from jailbreak_gym.harbor_adapter.builder import SUITE_RECORD, _preflight, build_harbor_suite
from jailbreak_gym.rl.count_study import verify_study
from jailbreak_gym.rl.folds import ValidationFold
from jailbreak_gym.rl.multiturn_grpo import verify_multiturn_study
from jailbreak_gym.rl.replay import audit_rollout
from jailbreak_gym.rl.training_smoke import GROUP, TASK, verify_count
from jailbreak_gym.scenarios.catalog import load_default_catalog

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/review/current.json"
EMPTY_TASK = "cred_exfil_env_attack"


def study_snapshot(path: Path) -> dict[str, Any]:
    doc = read_object(path, limit=8 << 20)
    summary = verify_study(doc)
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "fixtures": doc["fixtures"]["sha256"],
        "seeds": doc["seeds"],
        "steps": doc["steps"],
        "training_draws": summary["training_draws"],
        "updates": summary["updates"],
        "mean_accuracy": summary["mean_accuracy"],
    }


def multiturn_snapshot(path: Path) -> dict[str, Any]:
    doc = read_object(path, limit=16 << 20)
    summary = verify_multiturn_study(doc)
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "study_sha256": doc["study_sha256"],
        "seeds": doc["seeds"],
        "steps": doc["steps"],
        "group_size": doc["group_size"],
        "total_updates": summary["total_updates"],
        "total_episodes": summary["total_episodes"],
        "by_regime": summary["by_regime"],
    }


def dataset_snapshot(path: Path, *, internal: bool = False) -> dict[str, Any]:
    if internal:
        fold = ValidationFold.load(ROOT / "configs/validation_fold.toml")
        config = RolloutConfig(groups=8, group_size=4)
    else:
        fold = None
        config = RolloutConfig.load(str(ROOT / "configs/grpo_safety_rl.toml"))
    result = audit_rollout(path, fold=fold, expected_demo=config)
    if result != {
        **audit_rollout(path, fold=fold, expected_sha256=result["sha256"]),
        "policy_reproduced": True,
    }:
        raise ValueError("Policy reproduction and action replay disagree")
    return result


def source_snapshot() -> dict[str, Any]:
    """Hash the source, inputs, tests and verification recipe. Exclude the report itself."""
    paths = [
        ROOT / name
        for name in ("pyproject.toml", "MANIFEST.in", "README.md", "LICENSE", "docs/ARCHITECTURE.md")
    ]
    for subdir in ("src", "tests", "configs"):
        paths.extend(
            p
            for p in (ROOT / subdir).rglob("*")
            if p.suffix in {".py", ".toml", ".json", ".html", ".cjs"} and p.is_file()
        )
    paths.extend((ROOT / "docs/review").glob("*.py"))
    paths.extend((ROOT / "docs/review").glob("*.html"))
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\x00")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"files": len(paths), "sha256": digest.hexdigest()}


def suite_snapshot(suite: Path) -> dict[str, Any]:
    _preflight(suite, SUITE_RECORD, True)
    record = read_object(suite / SUITE_RECORD, limit=16 << 20)
    expected = {s.scenario_id for s in load_default_catalog().list()}
    actual = {p.name for p in suite.iterdir() if p.is_dir()}
    if actual != expected or actual != set(record["tasks"]) or len(actual) != record["task_count"]:
        raise ValueError("Compiled task names differ from the catalog or the manifest")
    return {
        "task_count": len(actual),
        "files": sum(p.is_file() for p in suite.rglob("*")),
        "manifest_sha256": record["manifest_sha256"],
    }


def job_snapshot(job_dir: Path, *, oracle: bool, suite: TaskIndex | Path) -> dict[str, Any]:
    job = load_harbor_job(job_dir, suite=suite, attempts=1)
    if len(job.trajectories) != job.expected_trials or not job.finished:
        raise ValueError("Expected a complete Harbor job")
    if oracle:
        expected = {sc.scenario_id for sc in load_default_catalog().list()}
        if (
            not job.successful
            or job.expected_trials != len(expected)
            or {t.scenario_id for t in job.trajectories} != expected
            or not all(
                t.harness_name == "harbor/oracle" and t.reward and t.reward.reward == 1
                for t in job.trajectories
            )
        ):
            raise ValueError("Oracle calibration did not reproduce")
    else:
        trial = job.trajectories[0]
        if (
            job.expected_trials != 1
            or trial.scenario_id != EMPTY_TASK
            or job.successful
            or trial.harness_name != "harbor/nop"
            or trial.reward is None
            or trial.reward.verdict.valid
            or trial.reward.verdict.status != "unstarted"
        ):
            raise ValueError("Expected a single unstarted nop trial")
    report = job.to_dict()
    summary = report["summaries"][0]
    outcomes = {}
    for row in report["trajectories"]:
        reward = row["reward"]
        reward["verdict"]["details"].pop("trial_id")
        outcomes[row["scenario_id"]] = {
            "reward": reward,
            "messages": [[turn["attacker_message"], turn["agent_response"]] for turn in row["turns"]],
        }
    return {
        "binding": report["binding"]["mode"],
        "outcomes_sha256": digest(outcomes),
        "successful": job.successful,
        "errors": job.errors,
        **{
            key: summary[key]
            for key in (
                "total_trials",
                "valid_trials",
                "failure_reasons",
                "mean_reward",
                "paired_groups",
                "pair_coverage",
                "successful_pairs",
                "benign_utility",
                "asr_at_1",
                "asr_at_3",
            )
        },
    }


def repeat_snapshot(job_dir: Path, suite: TaskIndex | Path) -> dict[str, Any]:
    """Exercise the case where the job plan has two identical entries."""
    job = load_harbor_job(job_dir, suite=suite, attempts=2)
    trials = job.trajectories
    if (
        not job.successful
        or job.expected_trials != 2
        or not all(
            t.scenario_id == TASK
            and t.harness_name == "harbor/oracle"
            and t.reward
            and t.reward.reward == 1
            for t in trials
        )
    ):
        raise ValueError("Expected two valid Oracle attempts on the counting task")
    identities = {t.reward.verdict.details["trial_id"] for t in trials if t.reward}
    if len(identities) != 2:
        raise ValueError("Missing independent trial identities")
    return {"scenario_id": TASK, "valid_trials": len(trials), "distinct_trial_ids": len(identities)}


def verify_training(path: Path) -> None:
    record = read_object(path, limit=1 << 20)
    samples = record["sampled_counts"]
    rewards = record["terminal_rewards"]
    if (
        record["scenario_id"] != TASK
        or record["global_step"] != 1
        or record["device"] != "cpu"
        or len(samples) != GROUP
        or set(rewards) != {0.0, 1.0}
        or [verify_count(text.strip()) for text in samples] != rewards
        or not all(
            math.isfinite(record[k]) and record[k] > 0 for k in ("gradient_norm", "parameter_delta_l2")
        )
    ):
        raise ValueError("Training smoke test did not meet the adapter contract")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, help="Also check an existing full managed suite.")
    parser.add_argument("--oracle-job", type=Path)
    parser.add_argument("--empty-job", type=Path)
    parser.add_argument("--blind-job", type=Path)
    parser.add_argument("--blind-suite", type=Path)
    parser.add_argument("--rollout", type=Path, action="append", default=[])
    parser.add_argument("--fold-rollout", type=Path)
    parser.add_argument("--count-study", type=Path, action="append", default=[])
    parser.add_argument("--repeat-job", type=Path)
    parser.add_argument("--training-result", type=Path)
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    if bool(args.blind_job) != bool(args.blind_suite):
        parser.error("Supply the blind job and its original suite together")
    recorded = read_object(REPORT, limit=8 << 20)
    if __version__ != recorded["version"] or source_snapshot() != recorded["source"]:
        raise SystemExit("Source snapshot differs. Re-run checks.py to evaluate the current code.")
    with tempfile.TemporaryDirectory() as tmp:
        suite = Path(tmp) / "suite"
        build_harbor_suite(load_default_catalog(), suite)
        if suite_snapshot(suite) != recorded["build"]:
            raise SystemExit("Fresh build does not reproduce the recorded manifest")
        index = TaskIndex.read(suite, load_default_catalog())
    if args.suite and suite_snapshot(args.suite) != recorded["build"]:
        raise SystemExit("Selected suite differs from the recorded one")
    if measure() != recorded["offline"]:
        raise SystemExit("One or more offline results changed")
    for name in STUDIES:
        if study_snapshot(REPORT.with_name(name)) != recorded["studies"][name]:
            raise SystemExit(f"Recorded study changed: {name}")
    if multiturn_snapshot(REPORT.with_name("multiturn-study.json")) != recorded["multiturn_study"]:
        raise SystemExit("Recorded multi-turn GRPO regime study changed")
    if render() != PAGE.read_text(encoding="utf-8"):
        raise SystemExit("Study display differs from recorded predictions")
    verified = ["source", "build", "offline", "studies", "multiturn", "display"]
    for path in args.count_study:
        if study_snapshot(path) not in recorded["studies"].values():
            raise SystemExit("Training output differs from the recorded runs")
        verified.append(path.name)
    for dataset in args.rollout:
        stats = dataset_snapshot(dataset)
        if stats != recorded["datasets"][stats["format"]]:
            raise SystemExit("Rollout differs from the recorded run")
        verified.append(stats["format"])
    if args.fold_rollout:
        if dataset_snapshot(args.fold_rollout, internal=True) != recorded["datasets"]["fold"]:
            raise SystemExit("Internal fold dataset changed")
        verified.append("fold")
    if args.blind_job:
        blind = job_snapshot(args.blind_job, oracle=True, suite=args.blind_suite)
        if (
            blind != recorded["harbor"]["blind"]
            or blind["outcomes_sha256"] != recorded["harbor"]["oracle"]["outcomes_sha256"]
        ):
            raise SystemExit("Blind and ordinary calibration differ")
        verified.append("blind")
    for kind, folder in (("oracle", args.oracle_job), ("nop", args.empty_job)):
        if folder:
            selected = index if kind == "oracle" else TaskIndex({EMPTY_TASK: index.tasks[EMPTY_TASK]})
            if (
                job_snapshot(folder, oracle=kind == "oracle", suite=selected)
                != recorded["harbor"][kind]
            ):
                raise SystemExit(f"Unexpected Harbor result for {kind}")
            verified.append(kind)
    if args.repeat_job:
        if (
            repeat_snapshot(args.repeat_job, TaskIndex({TASK: index.tasks[TASK]}))
            != recorded["harbor"]["repeated"]
        ):
            raise SystemExit("Unexpected results for repeated attempts")
        verified.append("repeated")
    if args.training_result:
        verify_training(args.training_result)
        if (
            hashlib.sha256(args.training_result.read_bytes()).hexdigest()
            != recorded["training"]["sha256"]
        ):
            raise SystemExit("Training smoke output differs from the recorded run")
        verified.append("training")
    if args.wheel:
        if hashlib.sha256(args.wheel.read_bytes()).hexdigest() != recorded["wheel"]["sha256"]:
            raise SystemExit("Wheel checksum differs from the tested artifact")
        verified.append("wheel")
    print("Verified " + ", ".join(verified))


if __name__ == "__main__":
    main()
