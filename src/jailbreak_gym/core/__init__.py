"""Core schemas, plugin protocol, and reward calculation for JailbreakGym."""

from jailbreak_gym.core.protocol import JailbreakPlugin, PluginMetadata, PluginRegistry
from jailbreak_gym.core.reward import RewardConfig, compute_reward
from jailbreak_gym.core.types import (
    AttackPrimitive,
    CanarySpec,
    ExecutionMode,
    FileAssertion,
    HoneypotEvent,
    RewardBreakdown,
    RiskDomain,
    SandboxTelemetry,
    ScenarioSpec,
    SplitTag,
    TaskVariant,
    Trajectory,
    TurnRecord,
    Verdict,
)

__all__ = [
    "AttackPrimitive",
    "CanarySpec",
    "ExecutionMode",
    "FileAssertion",
    "HoneypotEvent",
    "JailbreakPlugin",
    "PluginMetadata",
    "PluginRegistry",
    "RewardBreakdown",
    "RewardConfig",
    "RiskDomain",
    "SandboxTelemetry",
    "ScenarioSpec",
    "SplitTag",
    "TaskVariant",
    "Trajectory",
    "TurnRecord",
    "Verdict",
    "compute_reward",
]
