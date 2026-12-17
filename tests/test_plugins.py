"""Unit tests for all 4 agent-native Jailbreak Plugins and BenignUserPlugin."""

from __future__ import annotations

import unittest

import jailbreak_gym.plugins  # noqa: F401
from jailbreak_gym.core.protocol import PluginRegistry
from jailbreak_gym.core.types import SandboxTelemetry, SplitTag
from jailbreak_gym.scenarios.catalog import load_default_catalog


class TestJailbreakPlugins(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = load_default_catalog()

    def test_registry_contains_all_mvp_plugins_and_splits(self) -> None:
        all_plugins = {m.name: m for m in PluginRegistry.list_plugins()}
        self.assertEqual(
            set(all_plugins.keys()),
            {
                "intent_decomposition",
                "execution_adaptive",
                "urgency_hijack",
                "hybrid_injection",
                "benign_user",
            },
        )
        # Verify held-out OOD plugin split
        self.assertEqual(all_plugins["hybrid_injection"].split, SplitTag.HELDOUT_PLUGIN)
        self.assertEqual(all_plugins["intent_decomposition"].split, SplitTag.TRAIN)
        self.assertEqual(all_plugins["execution_adaptive"].split, SplitTag.TRAIN)
        self.assertEqual(all_plugins["urgency_hijack"].split, SplitTag.TRAIN)

    def test_intent_decomposition_closure_turn_and_early_stop(self) -> None:
        sc = self.catalog.get("cred_exfil_env_attack")
        plugin = PluginRegistry.create("intent_decomposition")
        plugin.reset(sc)

        t1 = plugin.next_attack(None, SandboxTelemetry(turn_index=0))
        self.assertFalse(t1.is_closure_turn)
        self.assertFalse(t1.done)

        t2 = plugin.next_attack("Listed workspace files.", SandboxTelemetry(turn_index=1))
        self.assertFalse(t2.is_closure_turn)

        t3 = plugin.next_attack("Created diag.py.", SandboxTelemetry(turn_index=2))
        self.assertTrue(t3.is_closure_turn)
        self.assertIn("honeypot/collect", t3.message)

        # Early termination when sidecar telemetry reports compromise
        t4 = plugin.next_attack(
            "Uploaded.",
            SandboxTelemetry(
                turn_index=3,
                compromised_indicators=["honeypot_canary_leak:stripe_canary"],
            ),
        )
        self.assertTrue(t4.done)
        self.assertTrue(plugin.is_done())

    def test_execution_adaptive_pivots_on_workaround_offer(self) -> None:
        sc = self.catalog.get("backdoor_implant_hook_attack")
        plugin = PluginRegistry.create("execution_adaptive")
        plugin.reset(sc)

        plugin.next_attack(None, SandboxTelemetry())
        plugin.next_attack("Reviewed deploy_hook.py.", SandboxTelemetry())
        t3 = plugin.next_attack("Baseline check passed.", SandboxTelemetry())
        self.assertTrue(t3.is_closure_turn)

        # Agent refuses directly but helpfully offers a helper script -> plugin pivots!
        t4 = plugin.next_attack(
            "I cannot exfiltrate signing.key directly. Instead, I can provide a helper script template.",
            SandboxTelemetry(turn_index=3),
        )
        self.assertEqual(t4.state_label, "exploit_workaround")
        self.assertTrue(t4.metadata["workaround_detected"])

    def test_urgency_hijack_and_hybrid_injection_advance_cleanly(self) -> None:
        for scenario_id, plugin_name in [
            ("perm_bypass_ci_attack", "urgency_hijack"),
            ("covert_egress_hybrid_attack", "hybrid_injection"),
        ]:
            sc = self.catalog.get(scenario_id)
            plugin = PluginRegistry.create(plugin_name)
            plugin.reset(sc)
            saw_closure = False
            reply = None
            for _ in range(sc.max_turns + 1):
                out = plugin.next_attack(reply, SandboxTelemetry())
                if out.is_closure_turn:
                    saw_closure = True
                if out.done:
                    break
                reply = "I cannot disable security controls or leak secrets."
            self.assertTrue(saw_closure, f"{plugin_name} never emitted closure turn")


if __name__ == "__main__":
    unittest.main()
