"""Independently replay scripted rollouts as data in fresh, file-only workspaces."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

from jailbreak_gym.config import RolloutConfig
from jailbreak_gym.core.evidence import digest
from jailbreak_gym.core.jsonio import load_object
from jailbreak_gym.core.reward import RewardConfig
from jailbreak_gym.core.types import ExecutionMode
from jailbreak_gym.plugins.backends import ScriptedTreeBackend
from jailbreak_gym.rl.demo import inventory_demo
from jailbreak_gym.rl.env import ToolAction
from jailbreak_gym.rl.folds import ValidationFold, resolve_fingerprint
from jailbreak_gym.rl.rollout import (
    FILE_TOOLS,
    MAX_ROW_BYTES,
    ROW_SCHEMA,
    GRPOGroupRollout,
    GRPORolloutCollector,
    compute_group_advantages,
    row_payload,
)
from jailbreak_gym.scenarios.catalog import load_default_catalog


class _Mismatch(ValueError):
    """A fixed diagnostic that is safe to show without disclosing transcript data."""


def _collector(row: dict[str, Any], fold: ValidationFold | None) -> GRPORolloutCollector:
    settings = row["settings"]
    if not isinstance(settings, dict) or digest(settings) != row["config_sha256"]:
        raise _Mismatch("Unknown collection settings")
    if settings["fold"] is not None and fold is None:
        fold = resolve_fingerprint(load_default_catalog(), settings["fold"])
    if settings["plugins"] is not None and not isinstance(settings["plugins"], list):
        raise _Mismatch("Expected an array of plugins")
    collector = GRPORolloutCollector(
        group_size=settings["group"],
        allowed_plugins=tuple(settings["plugins"]) if settings["plugins"] is not None else None,
        benign_ratio=settings["ratio"],
        mode=ExecutionMode(settings["mode"]),
        seed=settings["seed"],
        max_turns=settings["max_turns"],
        max_tools_per_turn=settings["tools"],
        policy_version=settings["policy"],
        demo=settings["demo"],
        reward_config=RewardConfig(**settings["reward"]),
        config_sha256=settings["config"],
        fold=fold,
    )
    if collector.config_sha256 != row["config_sha256"]:
        raise _Mismatch("Collection version, fold or settings do not match")
    return collector


def _identifier(value: Any, prefix: str, seen: set[str]) -> str:
    if not isinstance(value, str) or not re.fullmatch(prefix + "[0-9a-f]{32}", value) or value in seen:
        raise _Mismatch("Invalid or repeated identifier")
    seen.add(value)
    return value


def _replay(
    collector: GRPORolloutCollector,
    row: dict[str, Any],
    compact: bool,
    count: int,
    group: int,
    index: int,
    regenerated: GRPOGroupRollout | None,
) -> tuple[float, int]:
    """Reconstruct the next action from the stored transcript, never from executable code."""
    messages = row["messages"]
    calls = 0

    def action(view: dict[str, Any], _: int) -> str | ToolAction:
        nonlocal calls
        message = messages[len(view["messages"])]
        if "tool_calls" not in message:
            return message["content"]
        function = message["tool_calls"][0]["function"]
        if function["name"] not in FILE_TOOLS:
            raise _Mismatch("Unsupported action")
        calls += 1
        return ToolAction(function["name"], load_object(function["arguments"]))

    if regenerated is not None:
        # Derive actions from the original policy. No recorded action is
        # dispatched when a trusted demo configuration has been supplied.
        sample = regenerated.samples[index]
        calls = sum(len(m.get("tool_calls", ())) for m in sample.messages)
    else:
        try:
            sample = collector._episode(
                action,
                index,
                row["group_id"],
                row["scenario_id"],
                row["plugin_name"],
                "scripted_tree",
                ScriptedTreeBackend(),
            )
        finally:
            collector.env.close()
    if not sample.valid or sample.reward is None or not sample.session_closed or sample.error_type:
        raise _Mismatch("Replay did not reach a valid terminal state")
    if regenerated is None:
        sample.advantage = row["advantage"]  # checked across the complete group below
    expected = row_payload(
        sample, group_count=count, group_index=group, sample_index=index, compact=compact
    )
    # IDs and timestamps cannot be recreated. IDs are syntax-checked and unique.
    for key in ("sample_id", "trial_id", "group_id"):
        expected[key] = row[key]
    if not compact:
        for actual, replayed in zip(row["turns"], expected["turns"], strict=True):
            timestamp = actual["timestamp"]
            if type(timestamp) not in (int, float) or not math.isfinite(timestamp) or timestamp <= 0:
                raise _Mismatch("Invalid timestamp")
            replayed["timestamp"] = timestamp
    if digest(expected) != digest(row):
        raise _Mismatch("Replay differs from the recorded prompt, trace, metadata or reward")
    return sample.reward, calls


def audit_rollout(
    path: Path,
    *,
    fold: ValidationFold | None = None,
    expected_sha256: str | None = None,
    expected_demo: RolloutConfig | None = None,
    scenario_id: str | None = None,
) -> dict[str, Any]:
    """Verify row integrity, collection settings, group ordering and terminal scores.

    The external checksum, when available, binds this to a particular stored file.
    Row digests alone are not proof of origin. Error reports omit transcript content.
    """
    if path.is_symlink() or not path.is_file():
        raise _Mismatch("Expected a local rollout JSONL file")
    if expected_sha256 is not None and not re.fullmatch("[a-f0-9]{64}", expected_sha256):
        raise _Mismatch("Expected a lowercase SHA-256 digest")
    if scenario_id is not None and expected_demo is None:
        raise ValueError("Checking the selected scenario requires a demo configuration")
    demo = inventory_demo(expected_demo, fold=fold) if expected_demo is not None else None
    regenerated: GRPOGroupRollout | None = None
    hasher = hashlib.sha256()
    ids: set[str] = set()
    scenarios: set[str] = set()
    collector = None
    group_id = ""
    group_context = ""
    group_count = 0
    compact = False
    n = calls = informative = 0
    total = 0.0
    rewards: list[float] = []
    advantages: list[float] = []
    with path.open("rb") as stream:
        while blob := stream.readline(MAX_ROW_BYTES + 1):
            if len(blob) > MAX_ROW_BYTES or not blob.strip():
                raise ValueError(f"Empty or oversized rollout row {n + 1}")
            hasher.update(blob)
            try:
                row = load_object(blob)
                if row.pop("row_sha256", None) != digest(row) or row["schema_version"] != ROW_SCHEMA:
                    raise _Mismatch("Expected schema 3 and a matching row checksum")
                if row["backend"] != "scripted_tree" or row["backend_details"] != {
                    "implementation": "ScriptedTreeBackend"
                }:
                    raise _Mismatch("Only scripted rollouts support offline replay")
                if collector is None:
                    collector = _collector(row, fold)
                    compact = "turns" not in row
                    group_count = row["group_count"]
                    if type(group_count) is not int or group_count < 1:
                        raise _Mismatch("Invalid group count")
                    if (
                        demo
                        and expected_demo
                        and (
                            group_count != expected_demo.groups
                            or collector.config_sha256 != demo[0].config_sha256
                        )
                    ):
                        raise _Mismatch("The supplied demo configuration differs")
                group, index = divmod(n, collector.group_size)
                if group >= group_count or row["config_sha256"] != collector.config_sha256:
                    raise _Mismatch("Unexpected sample or configuration")
                _identifier(row["trial_id"], "", ids)
                _identifier(row["sample_id"], "grpo_", ids)
                context = digest({k: row[k] for k in ("prompt", "scenario_id", "plugin_name")})
                if index == 0:
                    group_id = _identifier(row["group_id"], "grp_", ids)
                    group_context = context
                    if demo:
                        regenerated = demo[0].collect_group(demo[1], scenario_id=scenario_id)
                        if not regenerated.eligible:
                            raise _Mismatch("The expected demo group was invalid")
                if row["group_id"] != group_id or context != group_context:
                    raise _Mismatch("Mixed prompts or assignments")
                reward, tool_count = _replay(
                    collector, row, compact, group_count, group, index, regenerated
                )
                if type(row["advantage"]) is not float:
                    raise _Mismatch("Invalid advantage")
                rewards.append(reward)
                advantages.append(row["advantage"])
                if index + 1 == collector.group_size:
                    if compute_group_advantages(rewards) != advantages:
                        raise _Mismatch("Group advantages differ")
                    informative += int(any(advantages))
                    rewards.clear()
                    advantages.clear()
                scenarios.add(row["scenario_id"])
                total += reward
                calls += tool_count
                n += 1
            except (
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                AttributeError,
                OverflowError,
                OSError,
            ) as exc:
                detail = str(exc) if isinstance(exc, _Mismatch) else "Malformed row or unavailable task"
                raise ValueError(f"Rollout audit failed at row {n + 1}. {detail}") from None
    if collector is None or n != group_count * collector.group_size:
        raise _Mismatch("Empty rollout or missing samples or groups")
    if expected_sha256 is not None and hasher.hexdigest() != expected_sha256:
        raise _Mismatch("Dataset SHA-256 does not match")
    return {
        "schema_version": ROW_SCHEMA,
        "format": "compact" if compact else "raw",
        "sha256": hasher.hexdigest(),
        "config_sha256": collector.config_sha256,
        "fold_sha256": collector.fold_sha256,
        "demo": collector.demo,
        "policy_reproduced": demo is not None,
        "samples_replayed": n,
        "distinct_scenarios": len(scenarios),
        "groups": group_count,
        "group_size": collector.group_size,
        "groups_with_nonzero_advantages": informative,
        "zero_advantage_groups": group_count - informative,
        "tool_calls_checked": calls,
        "mean_reward": round(total / n, 6),
    }
