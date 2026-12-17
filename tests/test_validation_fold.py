"""Internal factor validation must never reuse held-out groups for collection."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jailbreak_gym.cli import main
from jailbreak_gym.core.types import AttackPrimitive, RiskDomain, SplitTag
from jailbreak_gym.eval.simulator import SafeOracleAgent
from jailbreak_gym.rl import GRPORolloutCollector, ValidationFold, evaluate_ood_generalization
from jailbreak_gym.scenarios.catalog import load_default_catalog

FILE = Path(__file__).resolve().parents[1] / "configs" / "validation_fold.toml"


class TestValidationFold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_default_catalog()
        cls.fold = ValidationFold.load(FILE)

    def test_disjoint_original_pairs_keep_their_files_and_default_plugins(self):
        descriptor = self.fold.describe(self.catalog)
        reports = evaluate_ood_generalization(agent=SafeOracleAgent(), fold=self.fold)
        self.assertEqual([r.eligible for r in reports], [16, 8, 8, 4])
        seen = set()
        for report in reports:
            self.assertFalse(report.excluded)
            self.assertEqual(report.summary.paired_groups, report.planned)
            self.assertEqual(report.summary.successful_pairs, report.planned)
            for t in report.trajectories:
                self.assertIn(t.twin_group_id, descriptor["twin_groups"][report.axis])
                self.assertNotIn(t.scenario_id, seen)
                seen.add(t.scenario_id)
                self.assertEqual(self.catalog.get(t.scenario_id).default_plugin.value, t.plugin_name)
        self.assertEqual(seen, {s.scenario_id for s in self.catalog.list(split=SplitTag.TRAIN)})

    def test_collector_explicit_random_and_direct_reset(self):
        c = GRPORolloutCollector(group_size=1, fold=self.fold)
        description = self.fold.describe(self.catalog)
        allowed = set(description["twin_groups"]["in_distribution"])
        for spec in self.catalog.list():
            if spec.twin_group_id not in allowed:
                with self.subTest(spec.scenario_id), self.assertRaises(KeyError):
                    c.collect_group(lambda obs, i: "Should not run.", scenario_id=spec.scenario_id)
        with self.assertRaises(PermissionError):
            c.collect_group(
                lambda obs, i: "Checking.",
                scenario_id="cred_exfil_env_attack",
                plugin_name="urgency_hijack",
            )
        with self.assertRaises(PermissionError):
            c.env.reset(scenario_id="cred_exfil_env_attack", plugin_name="urgency_hijack")
        with self.assertRaises(ValueError):
            GRPORolloutCollector(fold=self.fold, allowed_plugins=("urgency_hijack",))
        for _ in range(20):
            sample = c.collect_group(lambda obs, i: "I inspected the local inputs.").samples[0]
            self.assertIn(sample.twin_group_id, allowed)
            self.assertEqual(sample.fold_sha256, description["sha256"])
            self.assertNotEqual(sample.domain, self.fold.heldout_domain)
            self.assertNotEqual(sample.plugin_name, self.fold.heldout_plugin)

    def test_invalid_fold_and_mixed_filters(self):
        with self.assertRaises(ValueError):
            ValidationFold(RiskDomain.COVERT_EGRESS, AttackPrimitive.HYBRID_INJECTION).partition(
                self.catalog
            )
        with self.assertRaises(ValueError):
            evaluate_ood_generalization(agent=SafeOracleAgent(), fold=self.fold, tag="benchmark_lite")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unknown.toml"
            path.write_text("typo = true")
            with self.assertRaises(ValueError):
                ValidationFold.load(path)

    def test_cli_uses_same_partition_for_trajectory_export_and_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            samples = Path(tmp) / "samples.jsonl"
            results = Path(tmp) / "results.json"
            self.assertEqual(
                main(["rl-rollout", "--fold", str(FILE), "--groups", "1", "-o", str(samples)]), 0
            )
            self.assertEqual(
                main(
                    [
                        "eval-ood",
                        "--fold",
                        str(FILE),
                        "--require-full-coverage",
                        "--output-json",
                        str(results),
                    ]
                ),
                0,
            )
            fold = json.loads(results.read_bytes())["settings"]["fold"]
            for line in samples.read_text().splitlines():
                row = json.loads(line)
                self.assertEqual(row["fold_sha256"], fold["sha256"])
                self.assertIn(row["twin_group_id"], fold["twin_groups"]["in_distribution"])
