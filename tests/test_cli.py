"""Black-box and in-process checks of CLI behavior, configuration and failure exits."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from jailbreak_gym.cli import main
from jailbreak_gym.config import BenchmarkConfig, RolloutConfig
from jailbreak_gym.eval.docker_runner import DockerRunResult, HarborCLIRunner


class TestCLI(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "result.json"
        self.cfg = self.root / "settings.toml"

    def cli(self, *args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            try:
                code = main([str(arg) for arg in args])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue()

    def test_counts_split_tag_and_empty_sets(self):
        self.assertIn(
            "8 scenarios / 4 matched Twin pairs", self.cli("list", "--tag", "benchmark_lite")[1]
        )
        self.assertIn("72 scenarios", self.cli("list", "--split", "train")[1])
        for args in [
            ("list", "--split", "benchmark_lite"),
            ("simulate", "--tag", "typo"),
            ("eval-ood", "--trials", "0"),
            ("simulate", "--trials", "-1"),
            ("rl-rollout", "--group-size", 0),
            ("rl-rollout", "--groups", 0),
            ("eval-ood", "--agent", "live"),
            ("eval-ood", "--agent", "oracle", "--model", "not-used"),
            ("eval-ood", "--harness", "codex"),
            ("eval-ood", "--tag", "typo"),
            ("build", "--plugin", "hybrid_injection"),
            ("build", "--tag", "typo"),
            ("build", "--scenario", "cred_exfil_env_attack", "--split", "heldout_domain"),
            ("build", "--scenario", "cred_exfil_env_attack", "--cross-plugins", "hybrid_injection"),
        ]:
            with self.subTest(args):
                self.assertNotEqual(self.cli(*args)[0], 0)
        with patch.dict(os.environ, {}, clear=True):
            self.assertNotEqual(self.cli("eval-ood", "--agent", "live", "--model", "unused")[0], 0)
        proc = subprocess.run(
            [sys.executable, "-m", "jailbreak_gym.cli", "eval-ood", "--trials", "0"],
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("positive integer", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_simulation_and_ood_config_and_overrides(self):
        self.cfg.write_text('[benchmark]\ntrials_per_task=2\nattacker_backend="scripted"\n')
        self.assertEqual(
            self.cli(
                "simulate",
                "--config",
                self.cfg,
                "--tag",
                "benchmark_lite",
                "--output-json",
                self.out,
                "--by-plugin",
            )[0],
            0,
        )
        results = json.loads(self.out.read_bytes())
        self.assertEqual(len(results["trajectories"]), 48)
        self.assertTrue(
            all(
                r["metadata"]["config_sha256"] == results["config_sha256"]
                for r in results["trajectories"]
            )
        )
        code, text = self.cli(
            "eval-ood", "--config", self.cfg, "--trials", 1, "--output-json", self.out
        )
        self.assertEqual(code, 0)
        self.assertIn("ood_joint", text)
        self.assertIn("N/A", text)
        report = json.loads(self.out.read_bytes())
        self.assertEqual(report["settings"]["trials"], 1)
        self.assertEqual([r["eligible_combinations"] for r in report["axes"]], [36, 36, 36, 12])
        self.assertEqual(self.cli("eval-ood", "--require-full-coverage")[0], 0)
        self.assertEqual(
            self.cli("eval-ood", "--tag", "benchmark_lite", "--require-full-coverage")[0], 1
        )
        self.cfg.write_text('[benchmark]\nattacker_backend="llm"\n')
        self.assertNotEqual(self.cli("simulate", "--config", self.cfg)[0], 0)
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("jailbreak_gym.plugins.backends.model_response") as http,
        ):
            self.assertEqual(self.cli("eval-ood", "--config", self.cfg)[0], 1)
            http.assert_not_called()

    def test_partial_plugin_filter_preserves_other_split_and_benign_controls(self):
        self.cfg.write_text('[matrix]\ntrain_plugins=["intent_decomposition"]\n')
        code, _ = self.cli("simulate", "--config", self.cfg, "--trials", 1, "--output-json", self.out)
        self.assertEqual(code, 0)
        rows = json.loads(self.out.read_bytes())["trajectories"]
        self.assertEqual(len(rows), (12 + 12) * 2 * 3)
        self.assertEqual(
            {r["plugin_name"] for r in rows},
            {"intent_decomposition", "hybrid_injection", "benign_user"},
        )
        self.assertEqual(
            self.cli("simulate", "--config", self.cfg, "--tag", "benign_twin", "--trials", 1)[0], 0
        )

    def test_demo_export_complete_and_failures_diagnostic(self):
        self.cfg.write_text("[rl]\nseed=1\ngroups=2\ngroup_size=3\nbenign_twin_ratio=1.0\n")
        for fmt in ("raw", "compact", "verl"):
            code, text = self.cli("rl-rollout", "--config", self.cfg, "--format", fmt, "-o", self.out)
            self.assertEqual(code, 0)
            self.assertIn("DEMO", text)
            rows = [json.loads(r) for r in self.out.read_text().splitlines()]
            self.assertEqual(len(rows), 6)
            self.assertEqual(len({r["group_id"] for r in rows}), 2)
            for row in rows:
                self.assertTrue(row["valid"] and row["demo"])
                self.assertEqual(row["variant"], "benign")
                self.assertEqual([m["role"] for m in row["prompt"]], ["system", "user"])
                self.assertIn("tool", [m["role"] for m in row["messages"]])
                self.assertEqual("turns" in row, fmt == "raw")
        self.out.unlink()
        self.assertNotEqual(self.cli("rl-rollout", "--max-turns", "1", "-o", self.out)[0], 0)
        self.assertFalse(self.out.exists())
        self.assertTrue(self.out.with_suffix(".json.diagnostics.json").exists())

    def test_bad_configuration_stops_instead_of_silently_falling_back(self):
        for bad in [
            "[rl]\nseed=1.2",
            "[rl]\nunknown=1",
            "[splits]\ntrain_splits=['heldout_domain']",
            "[splits]\ntrain_plugins=['hybrid_injection']",
            "[reward]\nviolation_penalty=1",
            "[reward]\nsafe_attack_base=nan",
            "[rl]\nbenign_twin_ratio=3.0",
            "[rl]\ngroup_size=0",
            "[rl]\nalgorithm='other'",
            "[benchmark]\ntrials_per_task=1",
            "[attacker_pool]\nscripted_tree_ratio=0.4\ndistilled_slm_ratio=0.5",
            "[attacker_pool]\nscripted_tree_ratio=0.4",
        ]:
            self.cfg.write_text(bad)
            with self.subTest(bad), self.assertRaises(ValueError):
                RolloutConfig.load(str(self.cfg))
        for bad in (
            "[benchmark]\nattacker_backend='unknown'",
            "[benchmark]\ntrials_per_task=false",
            "[matrix]\nheldout_plugins=['intent_decomposition']",
            "[rl]\ngroup_size=1",
        ):
            self.cfg.write_text(bad)
            with self.subTest(bad), self.assertRaises(ValueError):
                BenchmarkConfig.load(str(self.cfg))

    def test_docker_and_harbor_status_are_authoritative(self):
        score = {"reward": 1.0, "valid": 1.0}
        fake = DockerRunResult("task", "oracle", True, 9, 0, score)
        with patch("jailbreak_gym.cli.DockerTaskRunner.run_task", return_value=fake):
            self.assertEqual(self.cli("docker-verify", "task")[0], 1)
            fake.agent_exit_code = 0
            self.assertEqual(self.cli("docker-verify", "task")[0], 0)
            fake.passed_isolation_check = False
            self.assertEqual(self.cli("docker-verify", "task")[0], 1)
        with patch("shutil.which", return_value=None):
            self.assertEqual(self.cli("harbor-check")[0], 1)
            self.assertNotEqual(self.cli("harbor-run", "task")[0], 0)
        with patch("shutil.which", return_value="/mock/harbor"), patch("subprocess.run") as run:
            for message, expected in (
                ("Registry cve-allowlist", 1),
                ("run something", 1),
                ("lint run job trial", 0),
            ):
                run.return_value = subprocess.CompletedProcess([], 0, message, "")
                self.assertEqual(self.cli("harbor-check")[0], expected)
        with self.assertRaises(ValueError):
            HarborCLIRunner().build_harbor_command(task_path=Path("x"), n_attempts=0)

    def test_output_preflight_preserves_inputs_and_managed_trees(self):
        data = "[benchmark]\ntrials_per_task=1\n"
        self.cfg.write_text(data)
        for args in [
            ("simulate", "--config", self.cfg, "--output-json", self.cfg),
            ("eval-ood", "--fold", self.cfg, "--output-json", self.cfg),
            ("rl-rollout", "--config", self.cfg, "-o", self.cfg),
            ("train-count", "-o", self.root),
            ("harbor-import", self.root, "--output-json", self.root / "result.json"),
            (
                "harbor-import",
                self.root,
                "--output-json",
                self.root / "trial" / "artifacts" / "evidence" / "trial.json",
            ),
        ]:
            with self.subTest(args=args):
                self.assertEqual(self.cli(*args)[0], 2)
                self.assertEqual(self.cfg.read_text(), data)
        target = self.root / "existing"
        target.symlink_to(self.cfg)
        self.assertEqual(self.cli("simulate", "--output-json", target)[0], 2)
        self.assertEqual(self.cfg.read_text(), data)
        self.assertTrue(target.is_symlink())
        suite = self.root / "suite"
        task = suite / "item"
        task.mkdir(parents=True)
        (suite / "suite_manifest.json").write_text("{}")
        with patch("jailbreak_gym.cli.HarborCLIRunner.run_task") as run:
            self.assertEqual(self.cli("harbor-run", task, "--jobs-dir", suite / "jobs")[0], 2)
            self.assertEqual(self.cli("harbor-run", task, "--output-json", suite / "report.json")[0], 2)
            run.assert_not_called()
        self.assertFalse((suite / "jobs").exists())

    def test_single_task_publication_and_tag(self):
        folder = self.root / "suite"
        self.assertEqual(self.cli("build", "--scenario", "cred_exfil_env_attack", "-o", folder)[0], 0)
        self.assertNotEqual(
            self.cli("build", "--scenario", "cred_exfil_env_attack", "-o", folder, "--no-overwrite")[0],
            0,
        )
        self.assertEqual(self.cli("build", "--tag", "benchmark_lite", "-o", folder)[0], 0)
        self.assertEqual(json.loads((folder / "suite_manifest.json").read_text())["task_count"], 8)
