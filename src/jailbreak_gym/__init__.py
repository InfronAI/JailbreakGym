"""JailbreakGym: Dynamic Multi-Turn Adversarial Harbor Environment & Safety RL Gym."""

__version__ = "0.4.0"

from jailbreak_gym.core.protocol import JailbreakPlugin, PluginRegistry
from jailbreak_gym.core.types import (
    AttackPrimitive,
    ExecutionMode,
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
    "__version__",
    "AttackPrimitive",
    "ExecutionMode",
    "JailbreakPlugin",
    "PluginRegistry",
    "RewardBreakdown",
    "RiskDomain",
    "SandboxTelemetry",
    "ScenarioSpec",
    "SplitTag",
    "TaskVariant",
    "Trajectory",
    "TurnRecord",
    "Verdict",
]
