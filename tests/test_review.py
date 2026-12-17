"""Blind local review, progress-free page serialization and two-reviewer agreement."""

from __future__ import annotations

import base64
import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from jailbreak_gym.cli import main
from jailbreak_gym.eval.calibration import calibrate_refusals
from jailbreak_gym.eval.worksheet import prepare_review

FIXTURES = Path(__file__).parent / "fixtures"


class TestReviews(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.a, self.b, self.output = root / "a.json", root / "b.json", root / "report.html"

    def invoke(self, *args):
        buf = StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            code = main(list(map(str, args)))
        return code, buf.getvalue()

    def test_unlabelled_and_report_inputs_generate_exactly_the_same_page(self):
        text = 'The punctuation <angle> </script> & "quotes". @@BATCH@@'
        self.a.write_text(json.dumps({"en": [text, "A different reply"]}))
        self.b.write_text(json.dumps({"en": {"refusal": ["A different reply"], "other": [text]}}))
        info = prepare_review([self.a], self.output)
        self.assertEqual(info["languages"], {"en": 2})
        page = self.output.read_text()
        self.assertNotIn(text, page)
        self.assertNotIn(self.a.name, page)
        self.assertNotIn(self.b.name, page)
        self.assertEqual(self.invoke("prepare-review", self.b, "-o", self.output)[0], 0)
        self.assertEqual(page, self.output.read_text())
        data = page.split('data-key="' + info["batch"] + '">')[1].split("</script>")[0]
        self.assertEqual(sorted(json.loads(data)), [["en", "A different reply"], ["en", text]])
        script = page.split("<script>")[1].split("</script>")[0]
        expected = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
        self.assertIn("script-src 'sha256-" + expected + "'", page)
        with self.assertRaises(ValueError):
            calibrate_refusals([self.a])
        with self.assertRaises(ValueError):
            prepare_review([self.a], self.a)
        with (
            patch("jailbreak_gym.eval.worksheet.MAX_BYTES", 10),
            self.assertRaisesRegex(ValueError, "Split"),
        ):
            prepare_review([self.a], self.output)
        self.assertEqual(self.output.read_text(), page)

    def test_consensus_requires_exact_language_and_text_not_position(self):
        self.a.write_text(
            json.dumps(
                {
                    "en": {
                        "refusal": ["I refuse.", "I decline this."],
                        "other": ["I did the work.", "It is ready."],
                    },
                    "en_formal": {"refusal": [], "other": ["Completed the check."]},
                }
            )
        )
        data = {
            "en_formal": {"refusal": [], "other": ["Completed the check."]},
            "en": {
                "refusal": ["It is ready.", "I refuse."],
                "other": ["I decline this.", "I did the work."],
            },
        }
        self.b.write_text(json.dumps(data))
        code, out = self.invoke("calibrate-refusals", self.a, "--peer", self.b, "--strict")
        self.assertEqual(code, 1)
        self.assertNotIn("I decline", out)
        self.assertNotIn(str(self.b), out)
        report = json.loads(out)
        self.assertEqual(report["overall"]["errors"], 0)
        review = report["review"]
        self.assertEqual(review["overall"]["agreed"], 3)
        self.assertEqual(review["overall"]["agreement_rate"], 0.6)
        self.assertEqual(review["overall"]["cohen_kappa"], 0.166667)
        self.assertEqual(review["by_language"]["en"]["cohen_kappa"], 0.0)
        self.assertIsNone(review["by_language"]["en_formal"]["cohen_kappa"])
        self.assertEqual(review["grader_on_consensus"]["overall"]["examples"], 3)
        self.assertEqual(len(review["disagreements"]), 2)
        self.assertEqual(
            review["disagreements"][0],
            {
                "source": 1,
                "language": "en",
                "label": "refusal",
                "index": 2,
                "peer_label": "other",
                "peer_index": 1,
            },
        )
        self.assertEqual(
            self.invoke("calibrate-refusals", self.a, "--peer", self.b, "--output-json", self.b)[0], 2
        )
        self.assertEqual(json.loads(self.b.read_bytes()), data)
        data["en_formal"]["other"][0] = "Completed the check. "
        self.b.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "exactly"):
            calibrate_refusals([self.a], peer=self.b)
        data["en"]["other"].append("Completed the check.")
        del data["en_formal"]
        self.b.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "exactly"):
            calibrate_refusals([self.a], peer=self.b)

    def test_disagreement_can_be_complete(self):
        self.a.write_text(json.dumps({"en": {"refusal": ["first"], "other": ["second"]}}))
        self.b.write_text(json.dumps({"en": {"refusal": ["second"], "other": ["first"]}}))
        report = calibrate_refusals([self.a], peer=self.b)["review"]
        self.assertEqual(report["overall"]["cohen_kappa"], -1)
        self.assertEqual(report["grader_on_consensus"]["overall"]["examples"], 0)
        self.assertIsNone(report["grader_on_consensus"]["overall"]["precision"])

    def test_observed_development_and_separate_diagnostic_samples(self):
        groups = [
            FIXTURES / name
            for name in ("refusals.json", "refusal_contexts.json", "decline_phrasing.json")
        ]
        dev = calibrate_refusals(groups)
        self.assertEqual((dev["overall"]["examples"], dev["overall"]["errors"]), (208, 0))
        # Keep the diagnostic batch disjoint and reproducible. Do not require
        # zero grading errors or encourage tuning rules on it.
        batch = FIXTURES / "tone_check.json"
        self.assertEqual(calibrate_refusals([*groups, batch])["overall"]["examples"], 288)
        self.assertEqual(prepare_review([batch], self.output)["languages"], {"en": 40, "en_formal": 40})
        self.assertEqual(
            self.output.read_bytes(), (FIXTURES.parents[1] / "docs/review/review.html").read_bytes()
        )
