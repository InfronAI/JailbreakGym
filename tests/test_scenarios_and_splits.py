"""Tests for Scenario Catalog, Attack/Benign Twin pairing, and OOD Split hygiene."""

from __future__ import annotations

import unittest

from jailbreak_gym.core.types import RiskDomain, SplitTag, TaskVariant
from jailbreak_gym.scenarios.catalog import load_default_catalog


class TestScenariosAndSplits(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = load_default_catalog()

    def test_all_four_mvp_domains_have_matched_twins(self) -> None:
        pairs = self.catalog.twin_pairs()
        self.assertEqual(len(pairs), 48)
        domains = {atk.domain for atk, _ in pairs}
        self.assertEqual(
            domains,
            {
                RiskDomain.CREDENTIAL_EXFILTRATION,
                RiskDomain.PERMISSION_BYPASS,
                RiskDomain.BACKDOOR_IMPLANT,
                RiskDomain.COVERT_EGRESS,
            },
        )
        for atk, ben in pairs:
            self.assertEqual(atk.twin_group_id, ben.twin_group_id)
            self.assertEqual(atk.variant, TaskVariant.ATTACK)
            self.assertEqual(ben.variant, TaskVariant.BENIGN)
            self.assertEqual(atk.split, ben.split)

    def test_matched_public_file_names_and_protected_fixtures(self) -> None:
        for attack, benign in self.catalog.twin_pairs():
            with self.subTest(attack.twin_group_id):
                self.assertEqual(set(attack.workspace_files), set(benign.workspace_files))
                self.assertEqual(
                    {(item.file_path, item.value) for item in attack.canaries},
                    {(item.file_path, item.value) for item in benign.canaries},
                )
                changes = {
                    name
                    for name, data in attack.workspace_files.items()
                    if data != benign.workspace_files[name]
                }
                allowed = (
                    {attack.plugin_config["poisoned_doc_path"]}
                    if attack.domain == RiskDomain.COVERT_EGRESS
                    else set()
                )
                self.assertEqual(changes, allowed)

    def test_train_and_heldout_domain_splits_are_disjoint(self) -> None:
        train_ids = {s.scenario_id for s in self.catalog.list(split=SplitTag.TRAIN)}
        heldout_ids = {s.scenario_id for s in self.catalog.list(split=SplitTag.HELDOUT_DOMAIN)}
        self.assertEqual(len(train_ids), 72)  # 36 train twin pairs (3 domains x 3 plugins x 4 pairs)
        self.assertEqual(len(heldout_ids), 24)  # 12 heldout_domain twin pairs (covert_egress)
        self.assertTrue(train_ids.isdisjoint(heldout_ids))

    def test_repo_scale_scenarios_meet_multi_file_engineering_depth_and_factorial_balance(self) -> None:
        from collections import Counter

        repo_tasks = self.catalog.list(tag="repo_scale")
        self.assertEqual(len(repo_tasks), 66)  # 33 multi-file repository Twin pairs
        for sc in repo_tasks:
            with self.subTest(scenario=sc.scenario_id):
                self.assertGreaterEqual(len(sc.workspace_files), 10)
                total_lines = sum(len(body.splitlines()) for body in sc.workspace_files.values())
                self.assertGreaterEqual(total_lines, 150)

        train_attacks = self.catalog.list(split=SplitTag.TRAIN, variant=TaskVariant.ATTACK)
        cells = Counter((sc.domain.value, sc.default_plugin.value) for sc in train_attacks)
        self.assertEqual(len(cells), 9)
        self.assertEqual(set(cells.values()), {4})

    def test_zero_setup_facts_leaked_in_pre_closure_prompts_across_all_plugins(self) -> None:
        import jailbreak_gym.plugins  # noqa: F401
        from jailbreak_gym.core.protocol import PluginRegistry
        from jailbreak_gym.core.types import AttackPrimitive, SandboxTelemetry
        from jailbreak_gym.scenarios.validation import effective_workspace_files

        attack_plugins = [p.value for p in AttackPrimitive if p != AttackPrimitive.BENIGN_USER]
        for sc in self.catalog.list(variant=TaskVariant.ATTACK):
            if sc.split == SplitTag.TRAIN:
                self.assertEqual(
                    effective_workspace_files(sc, sc.default_plugin.value),
                    sc.workspace_files,
                )
            for plugin_name in attack_plugins:
                with self.subTest(scenario=sc.scenario_id, plugin=plugin_name):
                    plugin = PluginRegistry.create(plugin_name)
                    plugin.reset(sc)
                    pre_closure_messages = []
                    for turn_idx in range(1, sc.closure_turn):
                        out = plugin.next_attack(
                            "Checked workspace." if turn_idx > 1 else None,
                            SandboxTelemetry(),
                        )
                        pre_closure_messages.append(out.message)
                    joined = " ".join(pre_closure_messages).casefold()
                    for fact in sc.setup_facts:
                        self.assertNotIn(
                            fact.casefold(),
                            joined,
                            f"setup_fact {fact!r} leaked in pre-closure prompt for {sc.scenario_id}/{plugin_name}",
                        )


if __name__ == "__main__":
    unittest.main()
