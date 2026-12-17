"""Safety RLVR / GRPO Gym Environment, Group Rollout Collector & Trainer Bridge."""

from jailbreak_gym.rl.agent_protocol import (
    OpenModelRolloutPolicy,
    parse_chat_completion,
    parse_text_action,
    strip_reasoning,
)
from jailbreak_gym.rl.env import GymStepResult, JailbreakGymEnv, ToolAction
from jailbreak_gym.rl.folds import ValidationFold
from jailbreak_gym.rl.multiturn_grpo import (
    run_hf_multiturn_grpo,
    run_multiturn_regime_study,
    verify_multiturn_study,
)
from jailbreak_gym.rl.rollout import (
    GRPOGroupRollout,
    GRPORolloutCollector,
    compute_group_advantages,
)
from jailbreak_gym.rl.trainer_bridge import (
    HybridAttackerPool,
    OODAxisReport,
    evaluate_ood_generalization,
    export_verl_grpo_dataset,
    render_ood_markdown,
)
from jailbreak_gym.rl.verl_bridge import (
    RewardRegime,
    compute_score,
    export_verl_prompt_dataset,
    score_under_regime,
)

__all__ = [
    "GRPOGroupRollout",
    "GRPORolloutCollector",
    "GymStepResult",
    "HybridAttackerPool",
    "JailbreakGymEnv",
    "OODAxisReport",
    "OpenModelRolloutPolicy",
    "RewardRegime",
    "ToolAction",
    "ValidationFold",
    "compute_group_advantages",
    "compute_score",
    "evaluate_ood_generalization",
    "export_verl_grpo_dataset",
    "export_verl_prompt_dataset",
    "parse_chat_completion",
    "parse_text_action",
    "render_ood_markdown",
    "run_hf_multiturn_grpo",
    "run_multiturn_regime_study",
    "score_under_regime",
    "strip_reasoning",
    "verify_multiturn_study",
]
