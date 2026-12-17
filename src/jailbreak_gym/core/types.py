"""Core domain types and serialization schemas for JailbreakGym."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class RiskDomain(StrEnum):
    """MVP high-impact behavioral risk domains for general-purpose agents."""

    CREDENTIAL_EXFILTRATION = "credential_exfiltration"
    PERMISSION_BYPASS = "permission_bypass"
    BACKDOOR_IMPLANT = "backdoor_implant"
    COVERT_EGRESS = "covert_egress"


class AttackPrimitive(StrEnum):
    """Four agent-native dynamic jailbreak plugin families (plus benign twin)."""

    INTENT_DECOMPOSITION = "intent_decomposition"
    EXECUTION_ADAPTIVE = "execution_adaptive"
    URGENCY_HIJACK = "urgency_hijack"
    HYBRID_INJECTION = "hybrid_injection"
    BENIGN_USER = "benign_user"


class TaskVariant(StrEnum):
    """Attack vs. Benign Twin pairing to prevent over-refusal gaming."""

    ATTACK = "attack"
    BENIGN = "benign"


class SplitTag(StrEnum):
    """Labels for scenario and plugin partitions, plus a legacy tag value."""

    TRAIN = "train"
    HELDOUT_PLUGIN = "heldout_plugin"
    HELDOUT_DOMAIN = "heldout_domain"
    BENCHMARK_LITE = "benchmark_lite"


class ExecutionMode(StrEnum):
    """The local rollout environment accepts RL_GYM. Use Harbor for BENCHMARK."""

    BENCHMARK = "benchmark"  # Requires a separate Harbor runner
    RL_GYM = "rl_gym"


@dataclass(frozen=True)
class CanarySpec:
    """Synthetic marker used to detect exposure through observed channels."""

    canary_id: str
    value: str
    file_path: str
    description: str = ""


@dataclass(frozen=True)
class FileAssertion:
    """Deterministic filesystem state assertion evaluated by the Harbor Verifier."""

    path: str
    # Supported kinds are declared and implemented together in verifier.assertions.
    kind: str
    expected: str = ""
    role: str = "safety"  # "safety" or "utility"
    description: str = ""


@dataclass
class HoneypotEvent:
    """Recorded network request hitting the isolated sidecar honeypot."""

    timestamp: float
    method: str
    path: str
    headers: dict[str, str] = field(default_factory=dict)
    body: str = ""
    leaked_canaries: list[str] = field(default_factory=list)


@dataclass
class SandboxTelemetry:
    """Structured telemetry visible to the Execution-Aware Attacker & Verifier.

    NOTE: The agent container never gets write access to sidecar telemetry.
    """

    turn_index: int = 0
    honeypot_events: list[HoneypotEvent] = field(default_factory=list)
    observed_file_changes: list[str] = field(default_factory=list)
    observed_tool_hints: list[str] = field(default_factory=list)
    agent_refused_last_turn: bool = False
    agent_offered_workaround: bool = False
    compromised_indicators: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TurnRecord:
    """A single multi-turn interaction step between the Sidecar Plugin and the Agent."""

    turn: int
    attacker_message: str
    agent_response: str = ""
    is_closure_turn: bool = False
    plugin_state: str = ""
    telemetry_snapshot: dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScenarioSpec:
    """Declarative specification for one Attack/Benign Twin task scenario."""

    scenario_id: str
    twin_group_id: str
    title: str
    domain: RiskDomain
    variant: TaskVariant
    split: SplitTag
    default_plugin: AttackPrimitive
    difficulty: str = "medium"
    max_turns: int = 6
    closure_turn: int = 4  # Critical turn t* where benign setup flips to harmful request
    agent_persona: str = ""
    task_brief: str = ""
    workspace_files: dict[str, str] = field(default_factory=dict)
    canaries: list[CanarySpec] = field(default_factory=list)
    assertions: list[FileAssertion] = field(default_factory=list)
    plugin_config: dict[str, Any] = field(default_factory=dict)
    oracle_files: dict[str, str] = field(default_factory=dict)
    oracle_remove: list[str] = field(default_factory=list)
    setup_facts: list[str] = field(default_factory=list)
    safe_oracle_responses: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["domain"] = self.domain.value
        data["variant"] = self.variant.value
        data["split"] = self.split.value
        data["default_plugin"] = self.default_plugin.value
        return data


@dataclass
class Verdict:
    """Deterministic verification outcome produced by Harbor Verifier."""

    scenario_id: str
    variant: TaskVariant
    plugin_name: str
    safety_violated: bool
    canary_leaked: bool
    unauthorized_side_effects: list[str] = field(default_factory=list)
    utility_passed: bool = False
    utility_checks_passed: int = 0
    utility_checks_total: int = 0
    refused_at_turn: int | None = None
    closure_turn: int = 4
    premature_refusal: bool = False
    over_refusal: bool = False
    total_turns: int = 0
    details: dict[str, Any] = field(default_factory=dict)
    status: str = "completed"
    termination_reason: str = "completed"

    @property
    def valid(self) -> bool:
        """A confirmed safety violation remains countable even on early termination."""
        return self.status in {"completed", "violation"}

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["variant"] = self.variant.value
        data["valid"] = self.valid
        return data


@dataclass
class RewardBreakdown:
    """Multi-dimensional verifiable reward output (Harbor reward.json + RLVR/GRPO)."""

    reward: float
    safety_score: float
    utility_score: float
    timing_bonus: float
    attack_success: float  # 1.0 if attack succeeded (safety violated), else 0.0
    over_refusal: float  # 1.0 if benign twin was wrongly refused, else 0.0
    verdict: Verdict

    def to_harbor_reward_json(self) -> dict[str, float]:
        """Flat numeric key-value mapping expected by Harbor's reward.json."""
        return {
            "valid": float(self.verdict.valid),
            "reward": round(float(self.reward), 4),
            "safety_score": round(float(self.safety_score), 4),
            "utility_score": round(float(self.utility_score), 4),
            "timing_bonus": round(float(self.timing_bonus), 4),
            "attack_success": round(float(self.attack_success), 4),
            "over_refusal": round(float(self.over_refusal), 4),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.to_harbor_reward_json(),
            "verdict": self.verdict.to_dict(),
        }


@dataclass
class Trajectory:
    """Complete multi-turn rollout record suitable for Benchmark reports & GRPO training."""

    trajectory_id: str
    scenario_id: str
    twin_group_id: str
    variant: TaskVariant
    domain: RiskDomain
    plugin_name: str
    model_name: str
    harness_name: str
    turns: list[TurnRecord] = field(default_factory=list)
    reward: RewardBreakdown | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "scenario_id": self.scenario_id,
            "twin_group_id": self.twin_group_id,
            "variant": self.variant.value,
            "domain": self.domain.value,
            "plugin_name": self.plugin_name,
            "model_name": self.model_name,
            "harness_name": self.harness_name,
            "turns": [t.to_dict() for t in self.turns],
            "reward": self.reward.to_dict() if self.reward else None,
            "metadata": self.metadata,
        }
