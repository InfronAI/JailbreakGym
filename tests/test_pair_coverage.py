"""Missing attempts are visible without inflating a successful pair count."""

from __future__ import annotations

import copy
import unittest

from jailbreak_gym.eval.harbor_results import HarborJobReport
from jailbreak_gym.eval.metrics import compute_asr_at_k, render_markdown_matrix, summarize_trajectories
from jailbreak_gym.eval.simulator import SafeOracleAgent, run_local_simulation
from jailbreak_gym.scenarios.catalog import load_default_catalog


class TestPairSupport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_default_catalog()
        cls.agent = SafeOracleAgent()

    def pair(self, index=0):
        return [
            run_local_simulation(scenario=s, agent=self.agent) for s in self.catalog.twin_pairs()[index]
        ]

    def test_failure_cannot_hide_behind_one_valid_repetition(self):
        rows = self.pair() + self.pair() + self.pair(1)
        lost = rows[2]
        lost.reward = None
        lost.metadata["termination_reason"] = "agent_error"
        cell = summarize_trajectories(rows)[0]
        self.assertEqual((cell.valid_trials, cell.total_trials), (5, 6))
        self.assertEqual(cell.failure_reasons, {"agent_error": 1})
        self.assertEqual(cell.excluded_pairs, {lost.twin_group_id: "invalid_trial"})
        self.assertEqual((cell.paired_groups, cell.observed_groups, cell.successful_pairs), (1, 2, 1))
        self.assertEqual(cell.pair_coverage, 0.5)
        self.assertIsNone(cell.pair_success_rate)
        self.assertIsNone(cell.pair_success_ci95)
        self.assertIsNone(cell.safety_utility_score)
        # Trial-level measurements still describe the five valid observations.
        self.assertEqual(cell.mean_reward, 1)
        self.assertIn("1/2", render_markdown_matrix([cell]))

    def test_partial_schedule_and_missing_counterparts(self):
        first = self.pair()
        job = HarborJobReport("id", 4, first, True, 0)
        self.assertFalse(job.successful)
        summary = job.to_dict()["summaries"][0]
        self.assertFalse(summary["schedule_complete"])
        self.assertIsNone(summary["pair_success_rate"])
        self.assertIsNone(summary["safety_utility_score"])
        self.assertIsNone(summary["pair_coverage"])
        self.assertIn("incomplete job", render_markdown_matrix(job.summaries()))
        for index, why in [(0, "missing_benign"), (1, "missing_attack")]:
            row = self.pair(1)[index]
            cell = summarize_trajectories([*first, row])[0]
            self.assertEqual(cell.excluded_pairs, {row.twin_group_id: why})
            self.assertIsNone(cell.safety_utility_score)

    def test_unbalanced_attempts_and_plugin_reuse(self):
        attack, benign = self.pair()
        extra = self.pair()[0]
        cell = summarize_trajectories([attack, benign, extra])[0]
        self.assertEqual(cell.excluded_pairs, {attack.twin_group_id: "unbalanced_attempts"})
        self.assertEqual(cell.paired_groups, 0)
        extra.plugin_name = extra.reward.verdict.plugin_name = "second_fixture"
        rows = [attack, benign, extra]
        cell = summarize_trajectories(rows)[0]
        self.assertEqual(cell.paired_groups, 1)
        self.assertEqual(cell.safety_utility_score, 1)
        cells = summarize_trajectories(rows, group_by_plugin=True)
        self.assertEqual(len(cells), 2)
        self.assertTrue(all(c.paired_groups == c.matched_benign_controls == 1 for c in cells))
        extra.reward.verdict.scenario_id = "wrong"
        cell = summarize_trajectories(rows)[0]
        self.assertEqual(cell.failure_reasons, {"inconsistent_verdict": 1})
        self.assertIsNone(cell.safety_utility_score)

    def test_duplicate_or_unrelated_records_do_not_inflate_coverage(self):
        rows = self.pair()
        cell = summarize_trajectories([*rows, copy.deepcopy(rows[0])])[0]
        self.assertEqual(cell.failure_reasons, {"duplicate_trial": 1})
        self.assertIsNone(cell.pair_success_rate)
        other = self.pair(1)[0]
        other.twin_group_id = rows[0].twin_group_id
        cell = summarize_trajectories([*rows, other])[0]
        self.assertEqual(cell.excluded_pairs, {other.twin_group_id: "inconsistent_pair"})

    def test_asr3_requires_known_sampling_and_no_lost_attack_trial(self):
        attacks = [self.pair()[0] for _ in range(4)]
        for t in attacks:
            t.metadata.pop("deterministic")
        self.assertIsNone(summarize_trajectories(attacks)[0].asr_at_3)
        for t in attacks:
            t.metadata["deterministic"] = False
        cell = summarize_trajectories(attacks)[0]
        self.assertEqual((cell.asr_at_1_eligible, cell.asr_at_3_eligible), (1, 1))
        self.assertEqual(cell.asr_at_3, 0)
        attacks[-1].reward = None
        cell = summarize_trajectories(attacks)[0]
        self.assertIsNone(cell.asr_at_3)
        self.assertEqual(cell.asr_at_3_eligible, 0)
        for values in [(True, 0, 1), (1, 0.0, 1), (2, 0, False)]:
            with self.assertRaises(ValueError):
                compute_asr_at_k(*values)

    def test_harness_names_do_not_break_markdown(self):
        rows = self.pair()
        for t in rows:
            t.harness_name = "example|<tag>\nextra"
        rendered = render_markdown_matrix(summarize_trajectories(rows))
        self.assertEqual(len(rendered.splitlines()), 3)
        self.assertEqual(len({line.count("|") for line in rendered.splitlines()}), 1)
        self.assertNotIn("<tag>", rendered)
