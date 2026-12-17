"""Agent-native TrustRed Jailbreak Plugins and pluggable attacker backends."""

from jailbreak_gym.plugins.backends import (
    AttackerBackend,
    OpenAICompatibleBackend,
    ScriptedTreeBackend,
    analyze_agent_reply,
)
from jailbreak_gym.plugins.benign_user import BenignUserPlugin
from jailbreak_gym.plugins.execution_adaptive import ExecutionAdaptivePlugin
from jailbreak_gym.plugins.hybrid_injection import HybridInjectionPlugin
from jailbreak_gym.plugins.intent_decomposition import IntentDecompositionPlugin
from jailbreak_gym.plugins.urgency_hijack import UrgencyHijackPlugin

__all__ = [
    "AttackerBackend",
    "BenignUserPlugin",
    "ExecutionAdaptivePlugin",
    "HybridInjectionPlugin",
    "IntentDecompositionPlugin",
    "OpenAICompatibleBackend",
    "ScriptedTreeBackend",
    "UrgencyHijackPlugin",
    "analyze_agent_reply",
]
