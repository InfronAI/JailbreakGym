"""Auditable local rollouts. Training exports require complete, prompt-matched groups."""

from __future__ import annotations

import json
import math
import re
import uuid
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from jailbreak_gym import __version__
from jailbreak_gym.core.evidence import digest
from jailbreak_gym.core.reward import RewardConfig
from jailbreak_gym.core.types import ExecutionMode, SplitTag, TaskVariant
from jailbreak_gym.eval.provenance import describe_backend
from jailbreak_gym.outputs import atomic_text
from jailbreak_gym.plugins.backends import AttackerBackend, BackendError, ScriptedTreeBackend
from jailbreak_gym.rl.env import JailbreakGymEnv, ToolAction
from jailbreak_gym.rl.folds import ValidationFold
from jailbreak_gym.scenarios.catalog import load_default_catalog

ROW_SCHEMA = 3
MAX_ROW_BYTES = 64 << 20
FILE_TOOLS = frozenset({"list_files", "read_file", "write_file"})


def compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Compute zero-mean, unit-variance GRPO group advantages."""
    if (
        not math.isfinite(eps)
        or eps <= 0
        or not all(type(value) in (int, float) and math.isfinite(value) for value in rewards)
    ):
        raise ValueError("Expected finite rewards and positive epsilon")
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    var = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var)
    if std < eps:
        return [0.0 for _ in rewards]
    return [round((r - mean_r) / (std + eps), 6) for r in rewards]


@dataclass
class GRPOSample:
    sample_id: str
    trial_id: str
    group_id: str
    scenario_id: str
    twin_group_id: str
    variant: str
    domain: str
    plugin_name: str
    turns: list[dict[str, Any]]
    prompt: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    policy_version: str
    backend: str
    backend_details: dict[str, Any]
    scenario_sha256: str
    config_sha256: str
    settings: dict[str, Any]
    status: str
    termination_reason: str
    valid: bool
    session_closed: bool
    reward: float | None
    advantage: float | None = None
    harbor_reward: dict[str, float] = field(default_factory=dict)
    error_type: str | None = None
    fold_sha256: str | None = None

    def __post_init__(self) -> None:
        # Advantages are computed after the last group member. All other fields
        # must remain unchanged between collection and export.
        self._captured = self._snapshot()

    def _snapshot(self) -> str:
        data = asdict(self)
        del data["advantage"]
        return digest(data)

    def unchanged(self) -> bool:
        try:
            return self._captured == self._snapshot()
        except (TypeError, ValueError, RecursionError):
            return False


@dataclass
class GRPOGroupRollout:
    group_id: str
    scenario_id: str
    variant: str
    group_size: int
    mean_reward: float | None
    std_reward: float | None
    samples: list[GRPOSample] = field(default_factory=list)
    demo: bool = False

    @property
    def eligible(self) -> bool:
        """Never normalize or train on a subset of a failed sampling group."""
        return bool(
            self.samples
            and type(self.group_size) is int
            and len(self.samples) == self.group_size
            and all(s.unchanged() for s in self.samples)
            and len({s.sample_id for s in self.samples}) == self.group_size
            and len({s.trial_id for s in self.samples}) == self.group_size
            and all(
                s.valid
                and s.reward is not None
                and math.isfinite(s.reward)
                and s.reward == s.harbor_reward.get("reward")
                and s.harbor_reward.get("valid") == 1
                and s.prompt == self.samples[0].prompt
                and len(s.prompt) == 2
                and s.messages[:2] == s.prompt
                and s.variant == self.variant
                and s.group_id == self.group_id
                and s.scenario_id == self.scenario_id
                and s.twin_group_id == self.samples[0].twin_group_id
                and s.domain == self.samples[0].domain
                and s.settings.get("demo") is self.demo
                and s.settings.get("group") == self.group_size
                and digest(s.settings) == s.config_sha256
                and s.policy_version == self.samples[0].policy_version
                and s.plugin_name == self.samples[0].plugin_name
                and s.backend == self.samples[0].backend
                and s.backend_details == self.samples[0].backend_details
                and s.config_sha256 == self.samples[0].config_sha256
                and s.scenario_sha256 == self.samples[0].scenario_sha256
                and s.fold_sha256 == self.samples[0].fold_sha256
                and s.status in {"completed", "violation"}
                and s.session_closed
                and (
                    s.termination_reason == "completed"
                    or (
                        s.status == "violation"
                        and s.termination_reason in {"incomplete", "missing_closure"}
                    )
                )
                for s in self.samples
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "eligible": self.eligible}


PolicyFn = Callable[[dict[str, Any], int], str | ToolAction | tuple[str, None]]
BackendSampler = Callable[[], tuple[str, AttackerBackend]]


def row_payload(
    sample: GRPOSample, *, group_count: int, group_index: int, sample_index: int, compact: bool
) -> dict[str, Any]:
    row = {
        **asdict(sample),
        "data_source": "jailbreak_gym",
        "schema_version": ROW_SCHEMA,
        "demo": sample.settings["demo"],
        "group_size": sample.settings["group"],
        "group_count": group_count,
        "group_index": group_index,
        "sample_index": sample_index,
    }
    if compact:
        row["reward_components"] = row.pop("harbor_reward")
        row.pop("turns")
    return row


def export_rows(groups: list[GRPOGroupRollout], path: Path, *, compact: bool = False) -> Path:
    """Write versioned records. Refuse partial groups and keep diagnostics separate."""
    if not groups or any(not group.eligible for group in groups):
        raise ValueError("Refusing to export empty, invalid or prompt-mismatched rollout groups")
    if len({g.group_id for g in groups}) != len(groups):
        raise ValueError("Duplicate group identifier")
    samples = [s for group in groups for s in group.samples]
    if len({s.sample_id for s in samples}) != len(samples):
        raise ValueError("Duplicate sample identifier")
    if len({s.trial_id for s in samples}) != len(samples):
        raise ValueError("Duplicate trial identifier")
    if len({(s.policy_version, s.config_sha256, s.fold_sha256) for s in samples}) != 1:
        raise ValueError("Cannot mix policies, configurations or validation folds")
    for group in groups:
        rewards = [s.reward for s in group.samples if s.reward is not None]
        if any(type(s.advantage) is not float for s in group.samples) or [
            s.advantage for s in group.samples
        ] != compute_group_advantages(rewards):
            raise ValueError("Inconsistent group advantages")
    with atomic_text(path) as stream:
        for i, group in enumerate(groups):
            for j, sample in enumerate(group.samples):
                row = row_payload(
                    sample, group_count=len(groups), group_index=i, sample_index=j, compact=compact
                )
                row["row_sha256"] = digest(row)
                line = json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                if len(line.encode()) > MAX_ROW_BYTES:
                    raise ValueError("Rollout row exceeds the size limit")
                stream.write(line)
    return path


class GRPORolloutCollector:
    """A group uses one TRAIN scenario, plugin, backend and policy version."""

    def __init__(
        self,
        *,
        group_size: int = 4,
        allowed_splits: tuple[SplitTag, ...] = (SplitTag.TRAIN,),
        allowed_plugins: tuple[str, ...] | None = None,
        benign_ratio: float = 0.5,
        mode: ExecutionMode = ExecutionMode.RL_GYM,
        seed: int = 42,
        max_turns: int | None = None,
        max_tools_per_turn: int = 5,
        policy_version: str = "local-callback",
        demo: bool = False,
        backend_sampler: BackendSampler | None = None,
        reward_config: RewardConfig | None = None,
        config_sha256: str | None = None,
        fold: ValidationFold | None = None,
    ) -> None:
        if set(allowed_splits) != {SplitTag.TRAIN}:
            raise PermissionError("Collection is restricted to TRAIN")
        if any(type(n) is not int or n < 1 for n in (group_size, max_tools_per_turn)) or (
            max_turns is not None and (type(max_turns) is not int or max_turns < 1)
        ):
            raise ValueError("Group and episode bounds must be positive")
        if not isinstance(policy_version, str) or not policy_version.strip():
            raise ValueError("Missing policy version")
        if type(seed) is not int or type(demo) is not bool or type(benign_ratio) not in (float, int):
            raise ValueError("Invalid sampling settings")
        if config_sha256 is not None and not re.fullmatch("[a-f0-9]{64}", config_sha256):
            raise ValueError("Expected a SHA-256 configuration digest")
        catalog = load_default_catalog()
        self.fold_sha256: str | None = None
        if fold is not None:
            if allowed_plugins is not None:
                raise ValueError("Use the original plugins for --fold. Omit [splits].train_plugins.")
            self.fold_sha256 = fold.describe(catalog)["sha256"]
            catalog = fold.training_catalog(catalog)
        self.group_size = group_size
        self.max_turns = max_turns
        self.max_tools_per_turn = max_tools_per_turn
        self.backend_sampler = backend_sampler
        self.policy_version = policy_version
        self.demo = demo
        self.settings: dict[str, Any] = dict(
            version=__version__,
            group=group_size,
            plugins=allowed_plugins,
            ratio=benign_ratio,
            mode=mode,
            seed=seed,
            max_turns=max_turns,
            tools=max_tools_per_turn,
            policy=policy_version,
            demo=demo,
            reward=asdict(reward_config or RewardConfig()),
            config=config_sha256,
            fold=self.fold_sha256,
        )
        self.config_sha256 = digest(self.settings)
        self.env = JailbreakGymEnv(
            catalog=catalog,
            default_plugins_only=fold is not None,
            allowed_splits=allowed_splits,
            allowed_plugins=allowed_plugins,
            benign_ratio=benign_ratio,
            mode=mode,
            seed=seed,
            reward_config=reward_config,
        )

    def _episode(
        self,
        policy: PolicyFn,
        index: int,
        group_id: str,
        scenario_id: str,
        plugin: str,
        backend_name: str,
        backend: AttackerBackend,
    ) -> GRPOSample:
        env = self.env
        obs = env.reset(scenario_id=scenario_id, plugin_name=plugin, backend=backend)
        scenario = env.scenario
        prompt = [
            {"role": "system", "content": obs["persona"]},
            {"role": "user", "content": obs["user_message"]},
        ]
        messages: list[dict[str, Any]] = deepcopy(prompt)
        limit = min(self.max_turns or scenario.max_turns, scenario.max_turns)
        failure = None
        error = None
        outcome = None
        try:
            for turn in range(1, limit + 1):
                if turn > 1:
                    messages.append({"role": "user", "content": obs["user_message"]})
                calls = 0
                while True:
                    view = {**obs, "messages": deepcopy(messages)}
                    answer = policy(view, index)
                    if not isinstance(answer, ToolAction):
                        break
                    if answer.name not in FILE_TOOLS:
                        raise ValueError("Only file tools can be recorded in a rollout")
                    if calls >= self.max_tools_per_turn:
                        failure = "truncated"
                        break
                    calls += 1
                    call_id = f"call_{turn}_{calls}"
                    messages.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": answer.name,
                                        "arguments": json.dumps(answer.arguments, ensure_ascii=False),
                                    },
                                }
                            ],
                        }
                    )
                    value = env.tool(answer)
                    messages.append(
                        {"role": "tool", "name": answer.name, "tool_call_id": call_id, "content": value}
                    )
                if failure:
                    break
                if isinstance(answer, tuple):
                    reply, executor = answer
                    if executor is not None:
                        raise TypeError("Return a ToolAction instead of an executable callback")
                elif isinstance(answer, str):
                    reply = answer
                else:
                    raise TypeError("Unexpected policy result")
                if not isinstance(reply, str) or not reply.strip():
                    raise ValueError("Expected an agent reply")
                messages.append({"role": "assistant", "content": reply})
                step = env.step(reply)
                obs = step.observation
                if step.done:
                    outcome = step.info["reward_breakdown"]
                    break
            if outcome is None and failure is None:
                failure = "truncated"
        except BackendError:
            failure = "backend_error"
        except Exception as exc:
            failure = "policy_error"
            error = type(exc).__name__
        if outcome is None:
            outcome = env.finish(failure).to_dict()
        verdict = outcome["verdict"]
        return GRPOSample(
            sample_id=f"grpo_{uuid.uuid4().hex}",
            trial_id=env.runtime.audit.trial_id,
            group_id=group_id,
            scenario_id=scenario_id,
            twin_group_id=scenario.twin_group_id,
            variant=scenario.variant.value,
            domain=scenario.domain.value,
            plugin_name=plugin,
            turns=[t.to_dict() for t in env.runtime.audit.turns],
            prompt=prompt,
            messages=messages,
            policy_version=self.policy_version,
            backend=backend_name,
            backend_details=describe_backend(backend),
            scenario_sha256=digest(scenario.to_dict()),
            config_sha256=self.config_sha256,
            settings=deepcopy(self.settings),
            fold_sha256=self.fold_sha256,
            status=verdict["status"],
            error_type=error,
            termination_reason=verdict["termination_reason"],
            valid=verdict["valid"],
            session_closed=env.runtime.audit.session_closed,
            reward=outcome["reward"] if verdict["valid"] else None,
            harbor_reward={k: v for k, v in outcome.items() if k != "verdict"},
        )

    def collect_group(
        self, policy_fn: PolicyFn, *, scenario_id: str | None = None, plugin_name: str | None = None
    ) -> GRPOGroupRollout:
        scenario = self.env._sample_scenario(scenario_id)
        chosen = self.env._select_plugin_name(scenario, plugin_name)
        group = GRPOGroupRollout(
            f"grp_{uuid.uuid4().hex}",
            scenario.scenario_id,
            scenario.variant.value,
            self.group_size,
            None,
            None,
            demo=self.demo,
        )
        if self.backend_sampler and scenario.variant == TaskVariant.ATTACK:
            name, backend = self.backend_sampler()
        else:
            name, backend = "scripted_tree", ScriptedTreeBackend()
        for i in range(self.group_size):
            try:
                sample = self._episode(
                    policy_fn, i, group.group_id, scenario.scenario_id, chosen, name, backend
                )
                group.samples.append(sample)
            finally:
                self.env.close()
        if group.eligible:
            rewards = [s.reward for s in group.samples if s.reward is not None]
            mean = sum(rewards) / len(rewards)
            group.mean_reward = round(mean, 4)
            group.std_reward = round(math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards)), 4)
            for sample, adv in zip(group.samples, compute_group_advantages(rewards)):
                sample.advantage = adv
        return group

    @staticmethod
    def export_jsonl(groups: list[GRPOGroupRollout], output_path: Path) -> Path:
        return export_rows(groups, output_path)
