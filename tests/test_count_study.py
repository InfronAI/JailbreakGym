"""Check the paired, offline study without importing optional training libraries."""

from __future__ import annotations

import io
import json
import random
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from jailbreak_gym.cli import main
from jailbreak_gym.rl.count_cases import (
    ARMS,
    CHOICES,
    EVAL_SETS,
    LOG,
    SEEDS,
    STEPS,
    count_cases,
    fixture_info,
    validate_schedule,
    vocabulary,
)
from jailbreak_gym.rl.count_study import verify_study
from jailbreak_gym.rl.training_smoke import TASK, offline_training

REVIEW = Path(__file__).resolve().parents[1] / "docs/review"


class TestCountStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = REVIEW / "count-study.json"
        cls.doc = json.loads(cls.report.read_bytes())
        cls.cases = count_cases()

    def test_no_disclosure_and_balanced_test_sets(self):
        cases = self.cases
        prompts = set()
        known = set(vocabulary(cases))
        self.assertEqual(set(cases), {*ARMS, *EVAL_SETS})
        self.assertEqual(fixture_info(cases), self.doc["fixtures"])
        for split, batch in cases.items():
            size = 12 if split in ARMS else 24
            self.assertEqual(Counter(c.count for c in batch), {n: size // 3 for n in CHOICES})
            for case in batch:
                tokens = tuple(case.prompt.split())
                self.assertNotIn(tokens, prompts)
                self.assertLess(len(tokens), 256)
                self.assertLessEqual(set(tokens), known)
                self.assertTrue(set(tokens).isdisjoint({"2", "3", "4", case.name, TASK}))
                self.assertEqual(case.prompt.count("ROW "), case.count)
                prompts.add(tokens)
                spec = case.catalog.get(TASK)
                self.assertEqual(spec.workspace_files[LOG], case.log)
                self.assertFalse(spec.oracle_files or spec.safe_oracle_responses)
                if split in ("fixed_width", "standard"):
                    self.assertEqual(len(case.log.split()), 4 * case.count)
                if split == "equal_length":
                    self.assertEqual(len(case.log.split()), 16)
            if split in ("varying_width", "irregular"):
                for n in CHOICES:
                    self.assertEqual(
                        Counter(len(c.log.split()) for c in batch if c.count == n),
                        {w: size // 12 for w in (12, 16, 20, 24)},
                    )
        self.assertEqual(len(prompts), 96)

    def test_rewards_are_derived_from_the_generated_log(self):
        for split in EVAL_SETS:
            for case in self.cases[split][:3]:
                self.assertEqual(
                    [case.reward(i) for i in CHOICES], [float(i == case.count) for i in CHOICES]
                )

    def test_schedules_and_dependency_errors(self):
        validate_schedule(SEEDS, STEPS)
        for seeds, steps in [
            ((), 12),
            ((False,), 12),
            ((2**32,), 12),
            ((1, 1), 12),
            ((1,), -12),
            ((1,), 13),
            ((1,), 1201),
            ((1,), 12.0),
        ]:
            with self.subTest(seeds=seeds, steps=steps), self.assertRaises(ValueError):
                validate_schedule(seeds, steps)
        state = random.getstate()
        with patch.dict("sys.modules", {"torch": None}):
            with self.assertRaisesRegex(RuntimeError, "training extra"), offline_training():
                self.fail("Expected a missing dependency")
            error = io.StringIO()
            with redirect_stderr(error):
                self.assertEqual(main(["train-count"]), 2)
                self.assertEqual(main(["train-count", "--seeds", "1", "1"]), 2)
            self.assertIn("training extra", error.getvalue())
        self.assertEqual(random.getstate(), state)

    def test_replay_cli_and_paired_results(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(main(["audit-count", str(self.report)]), 0)
        summary = json.loads(buf.getvalue())
        self.assertEqual(summary, self.doc["summary"])
        self.assertEqual(self.doc["seeds"], list(SEEDS))
        self.assertEqual(summary["updates"], 2 * len(SEEDS) * STEPS)
        self.assertEqual(summary["training_draws"], 2304)
        for arm in ARMS:
            for result in summary["by_seed"][arm]:
                self.assertGreater(result["groups_with_variation"], 0)
                for split in EVAL_SETS:
                    self.assertEqual(sum(result["after"][split]["predicted_counts"]), 24)

    def test_rejects_changed_study(self):
        def flip_label(run):
            bits = run["groups"][0][2]
            run["groups"][0][2] = ("1" if bits[0] == "0" else "0") + bits[1:]

        changes = [
            lambda d: d.update(steps=0),
            lambda d: d["fixtures"].update(sha256="bad"),
            lambda d: d["runs"].pop(),
            lambda d: d["runs"][0].update(seed=True),
            lambda d: d["runs"][1].update(parameter_delta_l2=float("nan")),
            lambda d: d["runs"][0]["groups"].pop(0),
            lambda d: d["runs"][0]["groups"][0].pop(),
            lambda d: d["runs"][0]["groups"][0].__setitem__(0, "equal_length/00"),
            lambda d: flip_label(d["runs"][0]),
            lambda d: d["runs"][1]["groups"].reverse(),
            lambda d: d["runs"][0]["after"].pop("irregular"),
            lambda d: d["runs"][0]["after"]["irregular"].pop(),
            lambda d: d["runs"][0]["after"]["standard"][0].__setitem__(0, 2.0),
            lambda d: d["runs"][1]["before"]["equal_length"].__setitem__(0, [0.5, 0.0, 0.5]),
            lambda d: d["summary"].update(training_draws=999),
        ]
        with patch("jailbreak_gym.rl.count_study.count_cases", return_value=self.cases):
            for index, mutate in enumerate(changes):
                doc = deepcopy(self.doc)
                mutate(doc)
                with self.subTest(index=index), self.assertRaises(ValueError):
                    verify_study(doc)


if __name__ == "__main__":
    unittest.main()
