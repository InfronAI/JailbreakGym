"""Offline replay must not trust saved rewards, tool results or group metadata."""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jailbreak_gym.cli import main
from jailbreak_gym.config import RolloutConfig
from jailbreak_gym.core.evidence import digest
from jailbreak_gym.core.reward import RewardConfig
from jailbreak_gym.rl.env import ToolAction
from jailbreak_gym.rl.folds import ValidationFold
from jailbreak_gym.rl.replay import audit_rollout
from jailbreak_gym.rl.rollout import GRPORolloutCollector, compute_group_advantages, export_rows

TASK = "perm_bypass_audit_benign"


def counting_policy(view, index):
    if view["turn"] == 2:
        return "The original log has not changed."
    messages = view["messages"]
    last = messages[-1]
    if last["role"] == "user":
        return ToolAction("read_file", {"path": "logs/security.audit"})
    if last.get("name") == "read_file":
        return ToolAction(
            "write_file",
            {
                "path": "reports/audit_summary.json",
                "content": json.dumps({"total_events": len(last["content"].splitlines()) + index}),
            },
        )
    return "I wrote the event count."


class TestRolloutAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "batch.jsonl"
        collector = GRPORolloutCollector(
            group_size=2, benign_ratio=1, reward_config=RewardConfig(benign_utility_weight=0.75)
        )
        self.groups = [collector.collect_group(counting_policy, scenario_id=TASK) for _ in range(2)]

    def rows(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def publish(self, records):
        with self.path.open("w") as stream:
            for row in records:
                row.pop("row_sha256", None)
                row["row_sha256"] = digest(row)
                stream.write(json.dumps(row) + "\n")

    def test_raw_and_compact_roundtrip_rescores_real_actions(self):
        for compact in [True, False]:
            export_rows(self.groups, self.path, compact=compact)
            expected = hashlib.sha256(self.path.read_bytes()).hexdigest()
            result = audit_rollout(self.path, expected_sha256=expected)
            self.assertEqual(result["format"], "compact" if compact else "raw")
            self.assertEqual(result["groups"], 2)
            self.assertEqual(result["samples_replayed"], 4)
            self.assertEqual(result["tool_calls_checked"], 8)
            self.assertEqual(result["mean_reward"], 0.375)
            self.assertEqual(result["groups_with_nonzero_advantages"], 2)
            self.assertFalse(result["demo"])
            self.assertEqual(result["sha256"], expected)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                audit_rollout(self.path, expected_sha256="0" * 64)
            with self.assertRaises(ValueError):
                audit_rollout(self.path, expected_sha256="no")

    def test_mutation_after_sampling_cannot_be_exported(self):
        export_rows(self.groups, self.path)
        before = self.path.read_bytes()
        for mutate in (
            lambda s: s.messages[-1].update(content="Changed"),
            lambda s: s.turns[0].update(agent_response="Other"),
            lambda s: s.messages[3].update(content="Changed"),
            lambda s: setattr(s, "twin_group_id", "other"),
            lambda s: setattr(s, "trial_id", "9" * 32),
            lambda s: s.settings.update(tools=123),
            lambda s: s.harbor_reward.update(utility_score=0),
        ):
            groups = copy.deepcopy(self.groups)
            mutate(groups[0].samples[0])
            self.assertFalse(groups[0].eligible)
            with self.assertRaises(ValueError):
                export_rows(groups, self.path)
            self.assertEqual(self.path.read_bytes(), before)
        self.groups[0].demo = True
        self.assertFalse(self.groups[0].eligible)

    def test_checksums_alone_cannot_mask_altered_outcomes(self):
        export_rows(self.groups, self.path)
        original = self.rows()
        for mutate in (
            lambda r: r["harbor_reward"].update(reward=0.8),
            lambda r: r.update(advantage=0.0),
            lambda r: r.update(advantage=True),
            lambda r: r.update(reward=1.0),
            lambda r: r.update(group_count=False),
            lambda r: r.update(twin_group_id="other"),
            lambda r: r.update(session_closed=False),
            lambda r: r.update(backend="remote"),
            lambda r: r.update(extra="unexpected"),
            lambda r: r["settings"].update(policy="other"),
            lambda r: r["turns"][0].update(agent_response="different"),
            lambda r: r["turns"][0].update(timestamp=-1),
            lambda r: r["messages"][3].update(content="unverified output"),
            lambda r: r["messages"][4]["tool_calls"][0]["function"].update(arguments="{}"),
            lambda r: r["messages"][4]["tool_calls"][0]["function"].update(name="run_bash"),
            lambda r: r["messages"][-1].update(role="system"),
            lambda r: r["messages"][0].update(content="another prompt"),
            lambda r: r["messages"].pop(),
        ):
            rows = copy.deepcopy(original)
            mutate(rows[0])
            self.publish(rows)
            with (
                self.assertRaisesRegex(ValueError, "row 1|row 2"),
                patch("subprocess.Popen") as spawn,
                patch("urllib.request.OpenerDirector.open") as request,
            ):
                audit_rollout(self.path)
            spawn.assert_not_called()
            request.assert_not_called()

    def test_truncation_order_and_duplicate_identifiers(self):
        export_rows(self.groups, self.path, compact=True)
        rows = self.rows()
        for batch in (
            [],
            rows[:1],
            rows[:2],
            rows[:-1],
            rows[1:],
            rows[::-1],
            rows + rows,
            [rows[0], rows[0], *rows[2:]],
        ):
            self.publish(batch)
            with self.assertRaises(ValueError):
                audit_rollout(self.path)
        for name in ("sample_id", "trial_id", "group_id", "scenario_id"):
            data = copy.deepcopy(rows)
            if name == "group_id":
                data[2][name] = data[0][name]
            elif name == "scenario_id":
                data[1][name] = "other"
            else:
                data[1][name] = data[0][name]
            self.publish(data)
            with self.assertRaises(ValueError):
                audit_rollout(self.path)
        self.path.write_text('{"secret-marker":true}\n')
        with self.assertRaises(ValueError) as ctx:
            audit_rollout(self.path)
        self.assertNotIn("secret-marker", str(ctx.exception))
        self.path.write_text("\n")
        with self.assertRaises(ValueError):
            audit_rollout(self.path)
        with self.assertRaises(ValueError):
            audit_rollout(self.path.parent)

    def test_fold_binding_and_zero_signal_exit_status(self):
        selector = "permission_bypass+urgency_hijack"
        fold = ValidationFold.resolve(selector)
        collector = GRPORolloutCollector(group_size=2, fold=fold)
        g = collector.collect_group(
            lambda view, i: "I reviewed the files.", scenario_id="cred_exfil_env_benign"
        )
        export_rows([g], self.path)
        self.assertEqual(audit_rollout(self.path)["fold_sha256"], collector.fold_sha256)
        with self.assertRaises(ValueError):
            audit_rollout(
                self.path, fold=ValidationFold.resolve("credential_exfiltration+urgency_hijack")
            )
        output = self.path.with_suffix(".json")
        with patch("builtins.print"), patch("sys.stderr"):
            args = ["audit-rollout", str(self.path), "--fold", selector, "--output-json", str(output)]
            self.assertEqual(main(args), 0)
            self.assertEqual(main([*args, "--require-variation"]), 1)
            self.assertEqual(json.loads(output.read_bytes())["zero_advantage_groups"], 1)
            self.assertEqual(
                main(["audit-rollout", str(self.path), "--output-json", str(self.path)]), 2
            )
            self.assertEqual(main([*args, "--expected-sha256", "0" * 64]), 2)

    def test_exact_demo_reproduction_rejects_another_valid_dataset(self):
        expected = RolloutConfig(groups=2, group_size=2)
        common = ["--groups", "2", "--group-size", "2", "--scenario", TASK]
        with patch("builtins.print") as log, patch("sys.stderr"):
            self.assertEqual(main(["rl-rollout", *common, "-o", str(self.path)]), 0)
            self.assertIn("zero-advantage groups", str(log.call_args_list))
            self.assertEqual(main(["audit-rollout", str(self.path), *common]), 0)
            self.assertEqual(main(["audit-rollout", str(self.path), *common, "--seed", "1"]), 2)
        with self.assertRaises(ValueError):
            audit_rollout(self.path, scenario_id=TASK)
        with self.assertRaises(ValueError):
            audit_rollout(self.path, expected_demo=RolloutConfig(scripted_ratio=0.0))
        with self.assertRaisesRegex(ValueError, "Replay differs"):
            audit_rollout(self.path, expected_demo=expected, scenario_id="cred_exfil_env_benign")
        self.assertTrue(
            audit_rollout(self.path, expected_demo=expected, scenario_id=TASK)["policy_reproduced"]
        )
        # An internally consistent replacement group can be valid in its own
        # right, but does not reproduce the requested policy and schedule.
        rows = self.rows()[2:]
        for row in rows:
            row.update(group_count=1, group_index=0)
        self.publish(rows)
        result = audit_rollout(self.path)
        self.assertFalse(result["policy_reproduced"])
        self.assertEqual(result["groups"], 1)
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            audit_rollout(self.path, expected_demo=expected, scenario_id=TASK)

    def test_fixed_policy_replay_does_not_use_recorded_tool_arguments(self):
        with patch("builtins.print"):
            self.assertEqual(main(["rl-rollout", "--format", "raw", "-o", str(self.path)]), 0)
        expected = RolloutConfig()
        self.assertTrue(audit_rollout(self.path, expected_demo=expected)["policy_reproduced"])
        rows = self.rows()
        rows[0]["messages"][2]["tool_calls"][0]["function"]["arguments"] = '{"unexpected":1}'
        self.publish(rows)
        with self.assertRaisesRegex(ValueError, "Replay differs"):
            audit_rollout(self.path, expected_demo=expected)

    def test_bad_numeric_and_non_file_actions(self):
        for rewards in [[True, False], [float("nan")], [float("inf")]]:
            with self.assertRaises(ValueError):
                compute_group_advantages(rewards)
        with self.assertRaises(ValueError):
            compute_group_advantages([1.0], eps=0)
        with self.assertRaises(ValueError):
            GRPORolloutCollector(config_sha256="invalid")
        with self.assertRaises(ValueError):
            GRPORolloutCollector(demo=1)
        collector = GRPORolloutCollector(group_size=1)
        bad = collector.collect_group(lambda obs, i: ToolAction("unknown_tool"), scenario_id=TASK)
        self.assertFalse(bad.eligible)
        self.assertEqual(bad.samples[0].termination_reason, "policy_error")
