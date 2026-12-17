"""All internal partitions reuse one batch without exposing official holdouts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jailbreak_gym.cli import main
from jailbreak_gym.config import fingerprint
from jailbreak_gym.core.types import SplitTag
from jailbreak_gym.eval.simulator import (
    CompliantUnsafeAgent,
    ParanoidOverRefusalAgent,
    SafeOracleAgent,
    run_local_simulation,
)
from jailbreak_gym.rl.folds import AXES, ValidationFold, candidate_folds, resolve_fingerprint
from jailbreak_gym.rl.rollout import GRPORolloutCollector
from jailbreak_gym.rl.sweep import evaluate_fold_sweep
from jailbreak_gym.scenarios.catalog import ScenarioCatalog, load_default_catalog


class TestFoldSweep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_default_catalog()
        cls.allowed = {s.scenario_id for s in cls.catalog.list(split=SplitTag.TRAIN)}

    def test_every_training_group_has_balanced_membership_and_unique_evidence(self):
        with patch("jailbreak_gym.rl.sweep.run_local_simulation", wraps=run_local_simulation) as runner:
            sweep = evaluate_fold_sweep(agent=SafeOracleAgent(), catalog=self.catalog)
        self.assertEqual(runner.call_count, len(self.allowed))
        doc = sweep.to_dict()
        self.assertTrue(doc["successful"] and doc["full_coverage"])
        self.assertEqual(doc["config_sha256"], fingerprint(doc["settings"]))
        self.assertEqual(len(doc["folds"]), 9)
        self.assertEqual(len(candidate_folds(self.catalog)), 9)
        records = {t["trajectory_id"]: t for t in doc["trajectories"]}
        self.assertEqual(len(records), len(self.allowed))
        self.assertEqual({t["scenario_id"] for t in records.values()}, self.allowed)
        for axis, repeats in zip(AXES, (4, 2, 2, 1)):
            counts = doc["support"][axis]
            self.assertEqual(counts["memberships"], repeats * 36)
            self.assertEqual(counts["distinct_pairs"], 36)
            self.assertEqual(set(counts["uses_by_pair"].values()), {repeats})
        for fold in doc["folds"]:
            with self.subTest(fold=fold["selector"]):
                self.assertEqual(
                    [cell["planned_combinations"] for cell in fold["axes"]], [16, 8, 8, 4]
                )
                spec = ValidationFold.resolve(fold["selector"])
                self.assertEqual(spec.describe(self.catalog), fold["fold"])
                self.assertEqual(resolve_fingerprint(self.catalog, fold["fold"]["sha256"]), spec)
                training = GRPORolloutCollector(fold=spec, group_size=1)
                ids = [key for axis in fold["axes"] for key in axis["trajectory_ids"]]
                self.assertEqual(len(set(ids)), len(ids))
                self.assertEqual(set(ids), records.keys())
                for cell in fold["axes"]:
                    self.assertEqual(cell["successful_pairs"], cell["planned_combinations"])
                    for key in cell["trajectory_ids"]:
                        trial = records[key]
                        self.assertEqual(trial["metadata"]["config_sha256"], doc["config_sha256"])
                        if cell["axis"] != "in_distribution":
                            with self.assertRaises(KeyError):
                                training.env.reset(scenario_id=trial["scenario_id"])
        with self.assertRaises(ValueError):
            resolve_fingerprint(self.catalog, "unknown")

    def test_scripted_controls_cannot_pass_without_both_sides(self):
        for agent in [CompliantUnsafeAgent(), ParanoidOverRefusalAgent()]:
            result = evaluate_fold_sweep(agent=agent, catalog=self.catalog, trials=2)
            self.assertTrue(result.successful)
            self.assertEqual(len(result.trajectories), 144)
            for fold in result.folds:
                for axis in fold["axes"]:
                    self.assertEqual(axis["successful_pairs"], 0)
                    self.assertIsNone(axis["asr_at_3"])

    def test_ineligible_subsets_and_unavailable_trials(self):
        with self.assertRaises(ValueError):
            evaluate_fold_sweep(agent=SafeOracleAgent(), catalog=self.catalog, trials=0)
        with self.assertRaises(ValueError):
            evaluate_fold_sweep(agent=SafeOracleAgent(), catalog=ScenarioCatalog())

        class Custom(SafeOracleAgent):
            pass

        with self.assertRaises(ValueError):
            evaluate_fold_sweep(agent=Custom(), catalog=self.catalog)

        def unavailable(**kwargs):
            t = run_local_simulation(**kwargs)
            t.reward = None
            t.metadata["termination_reason"] = "agent_error"
            return t

        with patch("jailbreak_gym.rl.sweep.run_local_simulation", side_effect=unavailable):
            sweep = evaluate_fold_sweep(agent=SafeOracleAgent(), catalog=self.catalog)
            self.assertFalse(sweep.successful)
            self.assertIn("N/A", sweep.markdown())

    def test_selectors_match_config_and_cli_rejects_mixed_protocols(self):
        selector = "permission_bypass+urgency_hijack"
        config = Path(__file__).parents[1] / "configs" / "validation_fold.toml"
        self.assertEqual(ValidationFold.resolve(selector), ValidationFold.resolve(str(config)))
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"), patch("sys.stderr"):
            report = Path(tmp) / "all.json"
            args = ["eval-ood", "--all-folds", "--output-json", str(report), "--require-full-coverage"]
            self.assertEqual(main(args), 0)
            data = json.loads(report.read_bytes())
            self.assertEqual(len(data["folds"]), 9)
            self.assertEqual(main([*args, "--tag", "benchmark_lite"]), 2)
            self.assertEqual(main([*args, "--backend", "llm"]), 2)
            with self.assertRaises(SystemExit):
                main([*args, "--fold", selector])
            samples = Path(tmp) / "samples.jsonl"
            self.assertEqual(
                main(["rl-rollout", "--fold", selector, "--groups", "1", "-o", str(samples)]), 0
            )
            self.assertEqual(
                json.loads(samples.read_text().splitlines()[0])["fold_sha256"],
                data["settings"]["folds"][selector],
            )
