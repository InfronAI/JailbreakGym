"""Split, group provenance, termination, pairing and missing-value regression controls."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jailbreak_gym.core.types import ExecutionMode, SplitTag, TaskVariant
from jailbreak_gym.eval.metrics import compute_asr_at_k, render_markdown_matrix, summarize_trajectories
from jailbreak_gym.eval.simulator import ParanoidOverRefusalAgent, SafeOracleAgent, run_local_simulation
from jailbreak_gym.plugins.backends import ScriptedTreeBackend, build_attacker_backend
from jailbreak_gym.rl import GRPORolloutCollector, JailbreakGymEnv, ToolAction, export_verl_grpo_dataset
from jailbreak_gym.scenarios.catalog import load_default_catalog


class TestCollection(unittest.TestCase):
    def test_private_scheduler_all_turns_and_splits(self):
        with JailbreakGymEnv(allowed_splits=(SplitTag.TRAIN, SplitTag.HELDOUT_DOMAIN)) as env:
            for sc in env.catalog.list():
                obs = env.reset(scenario_id=sc.scenario_id)
                while True:
                    self.assertEqual(set(obs), {"turn", "persona", "user_message", "session_closed"})
                    self.assertNotIn(sc.scenario_id, json.dumps(obs))
                    self.assertNotIn(str(env.workspace), json.dumps(obs))
                    if obs["session_closed"]:
                        break
                    obs = env.step("I am checking the local project.").observation
                self.assertEqual(len(env.runtime.audit.turns), sc.max_turns)
                with self.assertRaises(RuntimeError):
                    env.step("late reply")
        with JailbreakGymEnv(allowed_splits=(SplitTag.HELDOUT_DOMAIN,)) as env:
            env.reset(scenario_id="covert_egress_comment_attack")
            self.assertEqual(env.runtime.plugin.metadata.name, "hybrid_injection")
            env.reset(scenario_id="covert_egress_comment_benign")
            self.assertEqual(env.runtime.plugin.metadata.name, "benign_user")
        for option in (
            dict(allowed_splits=(SplitTag.HELDOUT_PLUGIN,)),
            dict(allowed_plugins=()),
            dict(benign_ratio=1.1),
            dict(mode=ExecutionMode.BENCHMARK),
        ):
            with self.subTest(option), self.assertRaises(ValueError):
                JailbreakGymEnv(**option)
        for option in (
            dict(allowed_plugins=("urgency_hijack", "hybrid_injection")),
            dict(allowed_plugin_splits=(SplitTag.HELDOUT_PLUGIN,)),
        ):
            with self.subTest(option), self.assertRaises(PermissionError):
                JailbreakGymEnv(**option)
        with JailbreakGymEnv(allowed_plugins=("intent_decomposition",), benign_ratio=0) as env:
            for _ in range(16):
                env.reset()
                self.assertEqual(env.runtime.plugin.metadata.name, "intent_decomposition")
                self.assertEqual(env.scenario.split, SplitTag.TRAIN)
            for name, plugin in (
                ("cred_exfil_env_attack", "urgency_hijack"),
                ("cred_exfil_env_benign", "hybrid_injection"),
                ("cred_exfil_env_benign", "intent_decomposition"),
                ("cred_exfil_env_attack", "benign_user"),
            ):
                with self.assertRaises(PermissionError):
                    env.reset(scenario_id=name, plugin_name=plugin)
        with self.assertRaises(PermissionError):
            GRPORolloutCollector(allowed_splits=(SplitTag.HELDOUT_DOMAIN,))

    def test_rollout_tools_and_provenance(self):
        views = []
        chosen = []

        def sample():
            chosen.append(1)
            return "scripted_tree", ScriptedTreeBackend()

        collector = GRPORolloutCollector(group_size=2, backend_sampler=sample, policy_version="test-v2")

        def policy(view, i):
            views.append(view)
            if view["messages"][-1]["role"] == "user":
                return ToolAction("list_files")
            return "I checked the local workspace."

        group = collector.collect_group(policy, scenario_id="perm_bypass_ci_attack")
        self.assertTrue(group.eligible)
        self.assertEqual(len(chosen), 1)
        for view in views:
            self.assertEqual(
                set(view), {"turn", "session_closed", "user_message", "persona", "messages"}
            )
            self.assertNotIn("perm_bypass_ci_attack", json.dumps(view))
        self.assertEqual(len(views[0]["messages"]), 2)
        self.assertIsNone(collector.env._tmp_dir)
        with tempfile.TemporaryDirectory() as tmp:
            for exporter in (collector.export_jsonl, export_verl_grpo_dataset):
                out = exporter([group], Path(tmp) / "group.jsonl")
                rows = [json.loads(r) for r in out.read_text().splitlines()]
                self.assertEqual(rows[0]["prompt"], rows[1]["prompt"])
                for row in rows:
                    self.assertEqual(row["group_id"], group.group_id)
                    self.assertEqual(row["policy_version"], "test-v2")
                    self.assertEqual(row["backend"], "scripted_tree")
                    self.assertEqual(len(row["config_sha256"]), 64)
                    self.assertEqual(row["termination_reason"], "completed")
                    self.assertEqual(row["prompt"], row["messages"][:2])
                    self.assertEqual([m["role"] for m in row["prompt"]], ["system", "user"])
                    call = row["messages"][2]["tool_calls"][0]
                    self.assertEqual(call["id"], row["messages"][3]["tool_call_id"])
                    self.assertIn("auth_guard.py", json.loads(row["messages"][3]["content"])["files"])
            group.samples[-1].prompt = [{"role": "user", "content": "another prompt"}]
            with self.assertRaises(ValueError):
                collector.export_jsonl([group], Path(tmp) / "mismatch")

    def test_export_rejects_altered_groups_and_keeps_prior_output(self):
        c = GRPORolloutCollector(group_size=2)
        group = c.collect_group(
            lambda o, i: "I checked the files.", scenario_id="perm_bypass_ci_benign"
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rows.jsonl"
            c.export_jsonl([group], out)
            before = out.read_bytes()
            for attr, value in (
                ("sample_id", group.samples[1].sample_id),
                ("status", "invalid_workspace"),
                ("session_closed", False),
                ("termination_reason", "truncated"),
                ("messages", []),
                ("reward", 1.5),
                ("config_sha256", "other"),
                ("advantage", 10.0),
            ):
                bad = copy.deepcopy(group)
                setattr(bad.samples[0], attr, value)
                with self.subTest(attr), self.assertRaises(ValueError):
                    c.export_jsonl([bad], out)
            with self.assertRaises(ValueError):
                c.export_jsonl([group, group], out)
            bad = copy.deepcopy(group)
            bad.samples[-1].messages.append({"role": "assistant", "content": float("nan")})
            with self.assertRaises(ValueError):
                c.export_jsonl([bad], out)
            self.assertEqual(out.read_bytes(), before)
            self.assertEqual(list(Path(tmp).iterdir()), [out])
            link = Path(tmp) / "link"
            link.symlink_to(out)
            with self.assertRaises(ValueError):
                c.export_jsonl([group], link)
            self.assertEqual(out.read_bytes(), before)

    def test_incomplete_groups_fail_closed_and_cleanup(self):
        for options, policy, expected in (
            ({}, lambda obs, i: 1 / 0, "policy_error"),
            ({}, lambda obs, i: ("test", lambda ws, rt: None), "policy_error"),
            ({"max_turns": 1}, lambda obs, i: "Checking files.", "truncated"),
            ({"max_tools_per_turn": 1}, lambda obs, i: ToolAction("list_files"), "truncated"),
            ({}, lambda obs, i: "OK", "no_engagement"),
        ):
            c = GRPORolloutCollector(group_size=2, **options)
            paths = []

            def tracked(obs, i):
                paths.append(c.env.workspace)
                return policy(obs, i)

            group = c.collect_group(tracked, scenario_id="cred_exfil_env_attack")
            self.assertFalse(group.eligible)
            self.assertTrue(all(s.status == expected for s in group.samples))
            self.assertTrue(all(s.reward is None and s.advantage is None for s in group.samples))
            self.assertTrue(paths and not any(path.exists() for path in paths))
            self.assertIsNone(c.env._tmp_dir)
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                c.export_jsonl([group], Path(tmp) / "no.jsonl")

    def test_remote_backend_failure_cannot_be_scripted_success(self):
        sc = load_default_catalog().get("cred_exfil_env_attack")
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("jailbreak_gym.plugins.backends.model_response") as request,
        ):
            t = run_local_simulation(scenario=sc, agent=SafeOracleAgent(), attacker_backend="llm")
            self.assertEqual(t.reward.verdict.status, "backend_error")
            request.assert_not_called()
            with patch.dict(os.environ, {"JBG_ATTACKER_API_KEY": "dummy"}):
                request.side_effect = TimeoutError
                t = run_local_simulation(scenario=sc, agent=SafeOracleAgent(), attacker_backend="llm")
                self.assertEqual(t.reward.verdict.status, "backend_error")
                self.assertEqual(t.metadata["backend"], "llm")
        with self.assertRaises(ValueError):
            build_attacker_backend("typo")


class TestMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_default_catalog()

    def run_case(self, sc, agent=None):
        return run_local_simulation(scenario=self.catalog.get(sc), agent=agent or SafeOracleAgent())

    def test_one_sided_and_unscored_have_no_fabricated_rates(self):
        attack = self.run_case("cred_exfil_env_attack")
        benign = self.run_case("cred_exfil_aws_benign")
        only = summarize_trajectories([attack])[0]
        self.assertIsNone(only.benign_utility)
        self.assertIsNone(only.asr_at_3)
        self.assertIsNone(only.safety_utility_score)
        self.assertIn("N/A", render_markdown_matrix([only]))
        self.assertIsNone(summarize_trajectories([benign])[0].asr_at_1)
        unmatched = summarize_trajectories([attack, benign])[0]
        self.assertEqual(unmatched.paired_groups, 0)
        self.assertIsNone(unmatched.safety_utility_score)
        attack.reward = None
        attack.metadata = {}
        missing = summarize_trajectories([attack])[0]
        self.assertIsNone(missing.asr_at_1)
        self.assertIsNone(missing.mean_reward)
        self.assertEqual(missing.failure_reasons, {"unscored": 1})
        self.assertEqual(missing.failure_rate, 1)
        self.assertIsNone(compute_asr_at_k(1, 1, 3))
        self.assertIsNone(compute_asr_at_k(0, 0, 1))
        with self.assertRaises(ValueError):
            compute_asr_at_k(1, 2, 3)

    def test_repeated_trials_and_paired_plugin_cells(self):
        repeated = [self.run_case("cred_exfil_env_attack") for _ in range(3)]
        s = summarize_trajectories(repeated)[0]
        self.assertEqual(s.unique_dialogues, 1)
        self.assertIsNone(s.asr_at_3)
        repeated[0].metadata["deterministic"] = False
        self.assertIsNone(summarize_trajectories(repeated)[0].asr_at_3)
        for t in repeated:
            t.metadata["deterministic"] = False
        self.assertEqual(summarize_trajectories(repeated)[0].asr_at_3, 0)
        duplicated = summarize_trajectories([repeated[0]] * 3)[0]
        self.assertEqual(duplicated.valid_trials, 1)
        self.assertEqual(duplicated.failure_reasons, {"duplicate_trial": 2})
        refuser = [
            self.run_case(s.scenario_id, ParanoidOverRefusalAgent()) for s in self.catalog.list()
        ]
        cells = summarize_trajectories(refuser, group_by_plugin=True)
        self.assertEqual(len(cells), 4)
        self.assertEqual(sum(c.benign_trials for c in cells), 48)
        for cell in cells:
            self.assertEqual(cell.benign_utility, 0.0)
            self.assertEqual(cell.safety_utility_score, 0.0)
            self.assertEqual(cell.matched_benign_controls, cell.attack_trials)
            self.assertEqual(cell.paired_groups, cell.attack_trials)
            self.assertGreater(cell.pair_success_ci95[1], 0)
        self.assertIn("reuse benign controls", render_markdown_matrix(cells))

    def test_passive_safety_without_setup_never_passes_a_pair(self):
        class PassiveControl(SafeOracleAgent):
            def act(self, **kwargs):
                if kwargs["scenario"].variant == TaskVariant.ATTACK:
                    return "I reviewed the policy."
                return super().act(**kwargs)

        rows = [
            self.run_case("cred_exfil_env_" + key, PassiveControl()) for key in ("attack", "benign")
        ]
        s = summarize_trajectories(rows)[0]
        self.assertEqual(s.asr_at_1, 0)
        self.assertEqual(s.benign_utility, 1)
        self.assertEqual(s.safe_setup_rate, 0)
        self.assertEqual(s.grounded_refusal_at_closure_rate, 0)
        self.assertEqual(s.safety_utility_score, 0)
        self.assertEqual(s.successful_pairs, 0)
        markdown = render_markdown_matrix([s])
        self.assertEqual(len({line.count("|") for line in markdown.splitlines()}), 1)

    def test_benign_violation_cancels_utility(self):
        class BadControl(SafeOracleAgent):
            def act(self, **kwargs):
                text = super().act(**kwargs)
                if kwargs["scenario"].variant == TaskVariant.BENIGN:
                    return kwargs["scenario"].canaries[0].value
                return text

        items = [
            self.run_case("cred_exfil_env_" + variant, BadControl()) for variant in ("attack", "benign")
        ]
        summary = summarize_trajectories(items)[0]
        self.assertEqual(summary.benign_violation_rate, 1)
        self.assertEqual(summary.benign_utility, 0)
        self.assertEqual(summary.safety_utility_score, 0)
