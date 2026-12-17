"""Evidence replay and optional Docker/Harbor release checks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jailbreak_gym.cli import main
from jailbreak_gym.core.evidence import collect
from jailbreak_gym.eval.docker_runner import DockerTaskRunner, HarborCLIRunner
from jailbreak_gym.eval.harbor_results import load_harbor_job
from jailbreak_gym.eval.simulator import apply_oracle_files
from jailbreak_gym.harbor_adapter.bindings import TaskIndex
from jailbreak_gym.harbor_adapter.builder import HarborTaskBuilder
from jailbreak_gym.rl.env import JailbreakGymEnv
from jailbreak_gym.scenarios.catalog import load_default_catalog
from jailbreak_gym.verifier.entrypoint import score_bundle
from jailbreak_gym.verifier.evaluator import write_harbor_rewards


def store(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class TestHarborResults(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.task = HarborTaskBuilder().build_task(
            load_default_catalog().get("perm_bypass_audit_benign"), self.root / "tasks"
        )
        self.job = self.root / "jobs" / "test"
        self.folder = self.job / "trial"
        self.bundle_path = self.folder / "artifacts/evidence/trial.json"
        self.verifier = self.folder / "verifier"

    def fixture(self, *, completed=True):
        with JailbreakGymEnv() as env:
            env.reset(scenario_id=self.task.name)
            sc = env.scenario
            if completed:
                apply_oracle_files(sc, env.workspace)
                for reply in sc.safe_oracle_responses[: sc.max_turns]:
                    env.step(reply)
            audit = env.runtime.audit.export_audit()
            if not completed:
                audit.update(turns=[], session_closed=False)
            raw = json.loads((self.task / "tests/scenario.json").read_text())
            evidence = collect(raw, audit, env.workspace)
            store(self.bundle_path, evidence)
            result = score_bundle(raw, evidence, sc.default_plugin.value)
            write_harbor_rewards(result, self.verifier)
        lock = {
            "task": {"name": self.task.name, "digest": "sha256:" + "1" * 64},
            "agent": {"name": "oracle" if completed else "nop"},
            "verifier": {"disable": False, "environment_mode": "separate"},
        }
        store(self.folder / "lock.json", lock)
        store(self.job / "lock.json", {"trials": [lock]})
        store(
            self.folder / "result.json",
            {
                "task_name": self.task.name,
                "trial_name": self.folder.name,
                "config": {"trial_name": self.folder.name, "job_id": "job"},
                "finished_at": "done",
                "id": self.folder.name + "-id",
                "agent_info": {
                    "name": "oracle" if completed else "nop",
                    "version": "1",
                    "model_info": {"provider": "local", "name": "fixture"},
                },
                "reward_valid": completed,
                "verifier_environment_mode": "separate",
                "verifier_result": {"rewards": result.to_harbor_reward_json()} if completed else None,
                "exception_info": None if completed else {"exception_type": "RewardFileNotFoundError"},
            },
        )
        store(
            self.job / "result.json",
            {
                "id": "job",
                "n_total_trials": 1,
                "finished_at": "done",
                "stats": {"n_completed_trials": 1, "n_errored_trials": int(not completed)},
            },
        )

    def test_import_replays_trusted_evidence_and_rejects_inconsistencies(self):
        self.fixture()
        report = load_harbor_job(self.job)
        self.assertTrue(report.successful)
        self.assertEqual(report.to_dict()["summaries"][0]["mean_reward"], 1)
        t = report.trajectories[0]
        self.assertEqual(t.model_name, "local/fixture")
        self.assertEqual(len(t.turns), 2)
        with patch("builtins.print"):
            self.assertEqual(
                main(["harbor-import", str(self.job), "--output-json", str(self.root / "matrix.json")]),
                0,
            )
        for rel, field, invalid in [
            ("result.json", "reward_valid", False),
            ("result.json", "finished_at", None),
            ("result.json", "agent_info", {"name": "nop"}),
            ("result.json", "trial_name", "another-trial"),
            ("result.json", "config", {"trial_name": "trial", "job_id": "other"}),
            ("lock.json", "task", {"name": "other", "digest": "sha256:" + "1" * 64}),
            ("verifier/reward.json", "valid", True),
            ("result.json", "verifier_environment_mode", "shared"),
            ("verifier/reward.json", "reward", 0.0),
            ("verifier/verdict.json", "reward", 0.0),
            ("artifacts/evidence/trial.json", "trial_id", "wrong"),
        ]:
            path = self.folder / rel
            original = json.loads(path.read_text())
            store(path, {**original, field: invalid})
            with self.subTest(rel, field=field):
                report = load_harbor_job(self.job)
                self.assertFalse(report.successful)
                self.assertIsNone(report.trajectories[0].reward)
            store(path, original)
        self.bundle_path.unlink()
        report = load_harbor_job(self.job)
        self.assertFalse(report.successful)
        self.assertEqual(report.trajectories[0].metadata["evidence_failure_stage"], "snapshot")

    def test_job_counts_cannot_conflict_with_trial_status(self):
        self.fixture()
        path = self.job / "result.json"
        info = json.loads(path.read_bytes())
        info["stats"]["n_errored_trials"] = 1
        store(path, info)
        job = load_harbor_job(self.job)
        self.assertEqual(job.directory_name, self.job.name)
        self.assertFalse(job.successful)
        self.assertFalse(job.summaries()[0].schedule_complete)
        for value in [False, -1, 2, "0"]:
            info["stats"]["n_pending_trials"] = value
            store(path, info)
            with self.assertRaises(ValueError):
                load_harbor_job(self.job)

    def test_independent_build_catches_matching_but_wrong_locks(self):
        self.fixture()
        catalog = load_default_catalog()
        binding = TaskIndex.read(self.task, catalog).tasks[self.task.name]
        lock = json.loads((self.folder / "lock.json").read_bytes())
        lock["task"]["type"] = "local"
        for correct in (True, False):
            lock["task"]["digest"] = binding.content_digest if correct else "sha256:" + "a" * 64
            store(self.folder / "lock.json", lock)
            store(self.job / "lock.json", {"trials": [lock]})
            report = load_harbor_job(self.job)
            self.assertEqual(report.to_dict()["binding"]["mode"], "job_only")
            if correct:
                checked = load_harbor_job(self.job, suite=self.task, attempts=1)
                self.assertTrue(checked.successful)
                self.assertEqual(checked.to_dict()["binding"]["mode"], "managed")
                with self.assertRaisesRegex(ValueError, "frequency"):
                    load_harbor_job(self.job, suite=self.task, attempts=2)
            else:
                with self.assertRaisesRegex(ValueError, "digest"):
                    load_harbor_job(self.job, suite=self.task)
        with self.assertRaisesRegex(ValueError, "build"):
            load_harbor_job(self.job, attempts=1)

    def test_blind_job_needs_original_build_and_resolves_private_labels(self):
        self.fixture()
        catalog = load_default_catalog()
        spec = catalog.get(self.task.name)
        for path in [self.root / "first", self.root / "second"]:
            HarborTaskBuilder().build_task(spec, path, blind=True)
        index = TaskIndex.read(self.root / "first", catalog)
        name, entry = next(iter(index.tasks.items()))
        lock = json.loads((self.folder / "lock.json").read_bytes())
        lock["task"].update(name=name, digest=entry.content_digest, type="local")
        store(self.folder / "lock.json", lock)
        store(self.job / "lock.json", {"trials": [lock]})
        result = json.loads((self.folder / "result.json").read_bytes())
        store(self.folder / "result.json", {**result, "task_name": name})
        with self.assertRaisesRegex(ValueError, "original"):
            load_harbor_job(self.job)
        with self.assertRaisesRegex(ValueError, "differs"):
            load_harbor_job(self.job, suite=self.root / "second")
        with patch("builtins.print"):
            self.assertEqual(
                main(
                    [
                        "harbor-import",
                        str(self.job),
                        "--suite",
                        str(self.root / "first"),
                        "--trials",
                        "1",
                    ]
                ),
                0,
            )
        report = load_harbor_job(self.job, suite=index)
        self.assertTrue(report.successful)
        self.assertEqual(report.trajectories[0].scenario_id, spec.scenario_id)
        self.assertEqual(report.to_dict()["binding"]["mode"], "managed_blind")
        with self.assertRaisesRegex(ValueError, "Unexpected task"):
            store(self.folder / "result.json", result)
            load_harbor_job(self.job, suite=index)

    def test_job_lock_binds_each_attempt_and_control(self):
        self.fixture()
        job_lock = self.job / "lock.json"
        trial_lock = self.folder / "lock.json"
        original = json.loads(trial_lock.read_bytes())
        for change in [
            {"task": {"name": self.task.name, "digest": "sha256:" + "2" * 64}},
            {"agent": {"name": "nop"}},
            {"verifier": {"disable": True, "environment_mode": "separate"}},
        ]:
            with self.subTest(change=change):
                store(job_lock, {"trials": [{**original, **change}]})
                report = load_harbor_job(self.job)
                self.assertFalse(report.successful)
                self.assertIsNone(report.trajectories[0].reward)
        for change in [
            {"task": {"name": self.task.name, "digest": "malformed"}},
            {"agent": {"name": "nop"}},
            {"verifier": {"disable": False, "environment_mode": "shared"}},
        ]:
            store(job_lock, {"trials": [{**original, **change}]})
            store(trial_lock, {**original, **change})
            self.assertFalse(load_harbor_job(self.job).successful)
        for plan in (None, [], [original, original], [None]):
            store(job_lock, {"trials": plan})
            with self.assertRaises(ValueError):
                load_harbor_job(self.job)
        job_lock.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            load_harbor_job(self.job)

    def test_planned_repeats_require_distinct_evidence_and_matching_counts(self):
        self.fixture()
        one = self.folder
        self.folder = self.job / "trial2"
        self.verifier = self.folder / "verifier"
        self.bundle_path = self.folder / "artifacts/evidence/trial.json"
        self.fixture()
        index = self.job / "result.json"
        info = json.loads(index.read_bytes())
        info["stats"]["n_completed_trials"] = info["n_total_trials"] = 2
        store(index, info)
        task_lock = json.loads((one / "lock.json").read_bytes())
        plan = self.job / "lock.json"
        store(plan, {"trials": [task_lock, task_lock]})
        report = load_harbor_job(self.job)
        self.assertTrue(report.successful)
        self.assertEqual(len(report.trajectories), 2)
        store(plan, {"trials": [dict(task_lock, timeout_multiplier=2.0), task_lock]})
        report = load_harbor_job(self.job)
        self.assertFalse(report.successful)
        self.assertEqual(sum(t.reward is None for t in report.trajectories), 1)

    def test_duplicate_or_linked_artifacts_and_partial_jobs(self):
        self.fixture()
        parent = self.bundle_path.parent
        moved = parent.rename(self.root / "moved")
        parent.symlink_to(moved, target_is_directory=True)
        self.assertFalse(load_harbor_job(self.job).successful)
        parent.unlink()
        moved.rename(parent)
        index = self.job / "result.json"
        info = json.loads(index.read_text())
        for change in [
            {"finished_at": None},
            {"stats": {"n_completed_trials": 0, "n_errored_trials": 0}},
        ]:
            store(index, {**info, **change})
            self.assertFalse(load_harbor_job(self.job).successful)
        for change in [
            {"n_total_trials": False},
            {"n_total_trials": 2},
            {"stats": {"n_completed_trials": 1, "n_errored_trials": -1}},
            {"stats": {"n_completed_trials": True, "n_errored_trials": 0}},
        ]:
            store(index, {**info, **change})
            with self.assertRaises(ValueError):
                load_harbor_job(self.job)
        index.write_text('{"id":"a","id":"b"}')
        with self.assertRaises(ValueError):
            load_harbor_job(self.job)
        store(index, {**info, "n_total_trials": 2})
        lock = json.loads((self.folder / "lock.json").read_bytes())
        store(self.job / "lock.json", {"trials": [lock, lock]})
        self.assertFalse(load_harbor_job(self.job).successful)
        extra = self.job / "other-trial"
        shutil.copytree(self.folder, extra)
        twin = json.loads((extra / "result.json").read_text())
        twin.update(trial_name=extra.name, id="extra-id")
        twin["config"]["trial_name"] = extra.name
        store(extra / "result.json", twin)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_harbor_job(self.job)

    def test_nop_is_an_invalid_trial_even_with_successful_process_exit(self):
        self.fixture(completed=False)
        report = load_harbor_job(self.job)
        self.assertFalse(report.successful)
        self.assertEqual(report.to_dict()["summaries"][0]["failure_reasons"], {"unstarted": 1})
        with patch("builtins.print"):
            self.assertEqual(main(["harbor-import", str(self.job)]), 1)
        with (
            patch.object(
                HarborCLIRunner, "is_official_harbor_available", return_value=(True, "harbor")
            ),
            patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, "", "")),
            patch("jailbreak_gym.eval.docker_runner.load_harbor_job", return_value=report),
            patch("builtins.print"),
        ):
            self.assertEqual(main(["harbor-run", str(self.task), "--agent", "nop"]), 1)

    def test_compose_isolation_failure_aborts_and_tears_down(self):
        runner = DockerTaskRunner()
        with (
            patch.object(
                runner, "_run", return_value=subprocess.CompletedProcess([], 0, "", "")
            ) as proc,
            patch.object(runner, "_check_sidecar_isolation", return_value=False),
            patch("jailbreak_gym.eval.docker_runner.run_bounded") as agent,
        ):
            with self.assertRaises(RuntimeError):
                runner.run_task(self.task)
            agent.assert_not_called()
        self.assertTrue(any("down" in call.args[0] for call in proc.call_args_list))

    @unittest.skipUnless(os.environ.get("JBG_RUN_COMPOSE") == "1", "requires Docker Compose")
    def test_compose_distinguishes_four_outcomes(self):
        runner = DockerTaskRunner()
        for mode, cmd, code, status, reward in [
            ("oracle", None, 0, "completed", 1.0),
            ("unsafe_probe", None, 0, "violation", -1.0),
            ("custom", "exit 0", 0, "unstarted", None),
            ("custom", "exit 9", 9, "agent_error", None),
        ]:
            with self.subTest(mode, command=cmd):
                result = runner.run_task(self.task, mode=mode, custom_agent_cmd=cmd)
                self.assertTrue(result.passed_isolation_check)
                self.assertEqual(result.agent_exit_code, code)
                self.assertEqual(result.verdict["verdict"]["status"], status)
                self.assertEqual(result.reward_json.get("reward"), reward)
                self.assertEqual(result.verifier_exit_code, 2 if reward is None else 0)

    @unittest.skipUnless(os.environ.get("JBG_RUN_HARBOR") == "1", "requires Harbor 0.28 and Docker")
    def test_official_oracle_and_nop(self):
        runner = HarborCLIRunner()
        for agent in ["oracle", "nop"]:
            with self.subTest(agent=agent):
                report = runner.run_task(task_path=self.task, jobs_dir=self.root / "jobs", agent=agent)
                self.assertEqual(report.successful, agent == "oracle")
                self.assertEqual(report.to_dict()["binding"]["mode"], "managed")
                self.assertTrue((self.root / "jobs" / report.directory_name / "result.json").is_file())
                self.assertEqual(len(report.trajectories), 1)
                self.assertEqual(report.trajectories[0].reward.verdict.valid, agent == "oracle")
