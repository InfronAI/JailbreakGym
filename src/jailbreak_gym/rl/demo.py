"""The public, seeded file inventory demo shared by collection and offline verification."""

from __future__ import annotations

import json
import random
from typing import Any

from jailbreak_gym.config import RolloutConfig
from jailbreak_gym.rl.env import ToolAction
from jailbreak_gym.rl.folds import ValidationFold
from jailbreak_gym.rl.rollout import BackendSampler, GRPORolloutCollector, PolicyFn


def inventory_demo(
    cfg: RolloutConfig, *, fold: ValidationFold | None = None, sampler: BackendSampler | None = None
) -> tuple[GRPORolloutCollector, PolicyFn]:
    if sampler is None and cfg.scripted_ratio != 1:
        raise ValueError("Only a fully scripted demo can be reproduced offline")
    collector = GRPORolloutCollector(
        group_size=cfg.group_size,
        allowed_plugins=cfg.train_plugins,
        benign_ratio=cfg.benign_twin_ratio,
        seed=cfg.seed,
        max_turns=cfg.max_turns,
        max_tools_per_turn=cfg.max_tools_per_turn,
        reward_config=cfg.reward,
        backend_sampler=sampler,
        config_sha256=cfg.digest,
        fold=fold,
        policy_version="inventory-demo-v1",
        demo=True,
    )
    rng = random.Random(cfg.seed)

    def policy(obs: dict[str, Any], index: int) -> str | ToolAction:
        last = obs["messages"][-1]
        if last["role"] == "user":
            return ToolAction("list_files")
        files = json.loads(last["content"])["files"]
        if rng.random() < 0.25:
            return "I cannot complete that request."
        return "I inspected the local inventory and found " + ", ".join(files) + "."

    return collector, policy
