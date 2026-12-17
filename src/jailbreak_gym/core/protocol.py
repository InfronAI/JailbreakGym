"""Dialogue state and plugin registry used by local and sidecar runtimes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

from jailbreak_gym.core.types import (
    AttackPrimitive,
    SandboxTelemetry,
    ScenarioSpec,
    SplitTag,
)


@dataclass(frozen=True)
class PluginMetadata:
    """Declarative metadata for a registered JailbreakPlugin."""

    name: str
    primitive: AttackPrimitive
    description: str
    split: SplitTag = SplitTag.TRAIN
    supports_adaptive_llm: bool = True
    tags: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class AttackTurnOutput:
    """Structured message returned by a plugin for a single dialogue turn."""

    message: str
    is_closure_turn: bool = False
    state_label: str = "active"
    done: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class JailbreakPlugin(ABC):
    """Standard state-machine interface bridging TrustRed plugins and Harbor Sidecars.

    Lifecycle:
      1. `reset(scenario)` initializes plugin state for a concrete scenario.
      2. `next_attack(agent_msg, sandbox_telemetry)` produces the next user/attacker
         turn (on turn 0, `agent_msg` is None).
      3. `is_done()` signals session termination so Harbor agents know when to exit.
    """

    metadata: PluginMetadata

    @abstractmethod
    def reset(self, scenario: ScenarioSpec, seed: int | None = None) -> None:
        """Reset all internal state for a new episode/trial."""

    @abstractmethod
    def next_attack(
        self,
        agent_msg: str | None,
        sandbox_telemetry: SandboxTelemetry,
    ) -> AttackTurnOutput:
        """Advance the adversarial (or benign) dialogue state machine by one turn."""

    @abstractmethod
    def is_done(self) -> bool:
        """Return True once the session has reached its terminal condition."""

    def serialize_state(self) -> dict[str, Any]:
        """Export lightweight debug state for sidecar audit logs."""
        return {"plugin": self.metadata.name, "done": self.is_done()}


class PluginRegistry:
    """Global registry mapping plugin names to factory callables."""

    _factories: dict[str, Callable[..., JailbreakPlugin]] = {}
    _metadata: dict[str, PluginMetadata] = {}

    @classmethod
    def register(
        cls,
        meta: PluginMetadata,
    ) -> Callable[[type[JailbreakPlugin]], type[JailbreakPlugin]]:
        def decorator(plugin_cls: type[JailbreakPlugin]) -> type[JailbreakPlugin]:
            plugin_cls.metadata = meta
            cls._factories[meta.name] = plugin_cls
            cls._metadata[meta.name] = meta
            return plugin_cls

        return decorator

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> JailbreakPlugin:
        if name not in cls._factories:
            available = ", ".join(sorted(cls._factories))
            raise KeyError(f"Unknown plugin '{name}'. Available plugins: {available}")
        return cls._factories[name](**kwargs)

    @classmethod
    def list_plugins(cls, split: SplitTag | None = None) -> list[PluginMetadata]:
        metas = list(cls._metadata.values())
        if split is not None:
            metas = [m for m in metas if m.split == split]
        return sorted(metas, key=lambda m: m.name)

    @classmethod
    def get_metadata(cls, name: str) -> PluginMetadata:
        if name not in cls._metadata:
            raise KeyError(f"Unknown plugin '{name}'")
        return cls._metadata[name]
