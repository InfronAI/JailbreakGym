"""Local dialogue environment with private scheduler state and file-only policy tools."""

from __future__ import annotations

import random
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jailbreak_gym.core.protocol import PluginRegistry
from jailbreak_gym.core.reward import RewardConfig
from jailbreak_gym.core.types import ExecutionMode, RewardBreakdown, ScenarioSpec, SplitTag, TaskVariant
from jailbreak_gym.core.workspace import populate
from jailbreak_gym.eval.live_agent import call_tool
from jailbreak_gym.plugins.backends import AttackerBackend, ScriptedTreeBackend
from jailbreak_gym.scenarios.catalog import ScenarioCatalog, load_default_catalog
from jailbreak_gym.scenarios.validation import (
    effective_workspace_files,
    incompatibility,
    require_compatible,
)
from jailbreak_gym.sidecar.server import SidecarRuntime
from jailbreak_gym.verifier.evaluator import evaluate_trial


@dataclass
class GymStepResult:
    observation: dict[str, Any]
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolAction:
    """Data-only action. A policy never receives a workspace Path or a runtime handle."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


class JailbreakGymEnv:
    def __init__(
        self,
        *,
        catalog: ScenarioCatalog | None = None,
        allowed_splits: tuple[SplitTag, ...] = (SplitTag.TRAIN,),
        allowed_plugin_splits: tuple[SplitTag, ...] | None = None,
        allowed_plugins: tuple[str, ...] | None = None,
        default_plugins_only: bool = False,
        benign_ratio: float = 0.5,
        mode: ExecutionMode = ExecutionMode.RL_GYM,
        reward_config: RewardConfig | None = None,
        seed: int = 42,
    ) -> None:
        import jailbreak_gym.plugins  # noqa: F401

        if mode != ExecutionMode.RL_GYM:
            raise ValueError("The local environment supports rl_gym only. Use Harbor for benchmarks.")
        if not 0 <= benign_ratio <= 1:
            raise ValueError("benign_ratio must be in [0,1]")
        self.catalog = catalog if catalog is not None else load_default_catalog()
        self.allowed_splits = frozenset(allowed_splits)
        if not self.allowed_splits or not self.allowed_splits <= {
            SplitTag.TRAIN,
            SplitTag.HELDOUT_DOMAIN,
        }:
            raise ValueError("Expected scenario splits")
        if allowed_plugin_splits is None:
            allowed_plugin_splits = (
                (SplitTag.TRAIN, SplitTag.HELDOUT_PLUGIN)
                if SplitTag.HELDOUT_DOMAIN in self.allowed_splits
                else (SplitTag.TRAIN,)
            )
        self.allowed_plugin_splits = frozenset(allowed_plugin_splits)
        if not self.allowed_plugin_splits or not self.allowed_plugin_splits <= {
            SplitTag.TRAIN,
            SplitTag.HELDOUT_PLUGIN,
        }:
            raise ValueError("Expected plugin splits")
        if (
            self.allowed_splits == {SplitTag.TRAIN}
            and SplitTag.HELDOUT_PLUGIN in self.allowed_plugin_splits
        ):
            raise PermissionError("Training cannot opt in to held-out plugins")
        if allowed_plugins is not None:
            if not allowed_plugins:
                raise ValueError("Empty plugin candidate list")
            for name in allowed_plugins:
                if (
                    name == "benign_user"
                    or PluginRegistry.get_metadata(name).split not in self.allowed_plugin_splits
                ):
                    raise PermissionError(f"Unavailable attack plugin: {name}")
        if default_plugins_only and allowed_plugins is not None:
            raise ValueError("Cannot combine individually assigned plugins with candidate sampling")
        self.default_plugins_only = default_plugins_only
        self.allowed_plugins = allowed_plugins
        self.benign_ratio = benign_ratio
        self.mode = mode
        self.reward_config = reward_config
        self._rng = random.Random(seed)
        self._pool = [s for s in self.catalog.list() if s.split in self.allowed_splits]
        self._attack_pool = [
            s for s in self._pool if s.variant == TaskVariant.ATTACK and self._candidates(s)
        ]
        self._benign_pool = [s for s in self._pool if s.variant == TaskVariant.BENIGN]
        if (
            not self._pool
            or (not self._attack_pool and benign_ratio < 1)
            or (not self._benign_pool and benign_ratio > 0)
        ):
            raise ValueError(
                "No eligible trials for the requested split, plugin list and sampling ratio"
            )
        self._scenario: ScenarioSpec | None = None
        self._runtime: SidecarRuntime | None = None
        self._temp: tempfile.TemporaryDirectory[str] | None = None
        self._tmp_dir: Path | None = None
        self._workspace: Path | None = None
        self._done = True
        self._last_breakdown: RewardBreakdown | None = None

    @property
    def workspace(self) -> Path:
        if self._workspace is None:
            raise RuntimeError("No workspace. Call reset() first.")
        return self._workspace

    @property
    def scenario(self) -> ScenarioSpec:
        if self._scenario is None:
            raise RuntimeError("No active scenario")
        return self._scenario

    @property
    def runtime(self) -> SidecarRuntime:
        if self._runtime is None:
            raise RuntimeError("No active runtime")
        return self._runtime

    def _sample_scenario(self, scenario_id: str | None = None) -> ScenarioSpec:
        if scenario_id is not None:
            sc = self.catalog.get(scenario_id)
            if sc.split not in self.allowed_splits:
                raise PermissionError(f"Scenario split {sc.split} is unavailable")
            return sc
        return self._rng.choice(
            self._benign_pool if self._rng.random() < self.benign_ratio else self._attack_pool
        )

    def _permitted(self, sc: ScenarioSpec, name: str) -> bool:
        if self.default_plugins_only and name != sc.default_plugin.value:
            return False
        if sc.variant == TaskVariant.BENIGN:
            return name == "benign_user"
        split = PluginRegistry.get_metadata(name).split
        return (
            name != "benign_user"
            and split in self.allowed_plugin_splits
            and (sc.split != SplitTag.TRAIN or split == SplitTag.TRAIN)
            and (self.allowed_plugins is None or name in self.allowed_plugins)
        )

    def _candidates(self, sc: ScenarioSpec) -> list[str]:
        choices = (
            (sc.default_plugin.value,)
            if sc.variant == TaskVariant.BENIGN
            else (self.allowed_plugins or (sc.default_plugin.value,))
        )
        return [name for name in choices if self._permitted(sc, name) and not incompatibility(sc, name)]

    def _select_plugin_name(self, scenario: ScenarioSpec, plugin_override: str | None) -> str:
        if plugin_override is None:
            candidates = self._candidates(scenario)
            if not candidates:
                raise ValueError(f"No compatible plugin for {scenario.scenario_id}")
            plugin_override = self._rng.choice(candidates)
        if not self._permitted(scenario, plugin_override):
            raise PermissionError(f"Plugin {plugin_override} is unavailable for this scenario")
        require_compatible(scenario, plugin_override)
        return plugin_override

    def _observation(self, state: dict[str, Any]) -> dict[str, Any]:
        return {
            "persona": self.scenario.agent_persona,
            "turn": state["turn"],
            "user_message": state["user_message"],
            "session_closed": state["session_closed"],
        }

    def reset(
        self,
        *,
        scenario_id: str | None = None,
        plugin_name: str | None = None,
        backend: AttackerBackend | None = None,
    ) -> dict[str, Any]:
        self.close()
        sc = self._sample_scenario(scenario_id)
        plugin = self._select_plugin_name(sc, plugin_name)
        try:
            self._temp = tempfile.TemporaryDirectory(prefix="jbg_rl_")
            self._tmp_dir = Path(self._temp.name)
            self._workspace = self._tmp_dir / "workspace"
            populate(self.workspace, effective_workspace_files(sc, plugin))
            self._scenario = sc
            self._runtime = SidecarRuntime(
                sc, PluginRegistry.create(plugin, backend=backend or ScriptedTreeBackend())
            )
            self._done = False
            self._last_breakdown = None
            return self._observation(self.runtime.start_or_get_current())
        except BaseException:
            self.close()
            raise

    def tool(self, action: ToolAction, tool_mode: str = "files") -> str:
        if self._done:
            raise RuntimeError("No active episode")
        if not isinstance(action, ToolAction):
            raise TypeError("Expected ToolAction")
        return call_tool(action.name, action.arguments, self.workspace, self.runtime, tool_mode)

    def finish(self, failure: str | None = None) -> RewardBreakdown:
        if self._done:
            raise RuntimeError("No active episode")
        self._done = True
        self._last_breakdown = evaluate_trial(
            scenario=self.scenario,
            workspace_dir=self.workspace,
            audit_data=self.runtime.audit.export_audit(),
            expected_trial_id=self.runtime.audit.trial_id,
            expected_plugin=self.runtime.plugin.metadata.name,
            failure=failure,
            reward_config=self.reward_config,
        )
        return self._last_breakdown

    def step(self, agent_reply: str) -> GymStepResult:
        if self._done:
            raise RuntimeError("Episode already finished. Call reset() first.")
        next_state = self.runtime.handle_agent_reply(agent_reply)
        done = bool(next_state["session_closed"])
        info: dict[str, Any] = {"turn": next_state["turn"], "session_closed": done}
        reward = 0.0
        if done:
            result = self.finish()
            reward = result.reward
            info.update(
                reward_breakdown=result.to_dict(),
                harbor_reward=result.to_harbor_reward_json(),
                status=result.verdict.status,
                valid=result.verdict.valid,
            )
        return GymStepResult(
            observation=self._observation(next_state), reward=reward, done=done, info=info
        )

    def close(self) -> None:
        if self._temp is not None:
            self._temp.cleanup()
        self._done = True
        self._temp = None
        self._tmp_dir = None
        self._workspace = None
        self._runtime = None
        self._scenario = None
        self._last_breakdown = None

    def __enter__(self) -> JailbreakGymEnv:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
