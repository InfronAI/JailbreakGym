"""Scenario catalog loader with Attack/Benign Twin pairing and Split filtering.

Built-in scenarios live as declarative `.toml` files (parsed via stdlib `tomllib`)
so teams and researchers can add new twin scenarios without writing glue code.
"""

from __future__ import annotations

import builtins
import tomllib
from dataclasses import fields
from pathlib import Path
from typing import Any

from jailbreak_gym.core.types import (
    AttackPrimitive,
    CanarySpec,
    FileAssertion,
    RiskDomain,
    ScenarioSpec,
    SplitTag,
    TaskVariant,
)
from jailbreak_gym.scenarios.validation import validate_scenario

DEFINITIONS_DIR = Path(__file__).parent / "definitions"


def _parse_scenario_entry(raw: dict[str, Any]) -> ScenarioSpec:
    if not isinstance(raw, dict):
        raise ValueError("Expected a scenario table")
    unknown = raw.keys() - {item.name for item in fields(ScenarioSpec)}
    if unknown:
        raise ValueError(f"Unknown scenario fields: {sorted(unknown)}")
    if not all(isinstance(raw.get(key, []), list) for key in ("canaries", "assertions")):
        raise ValueError("Expected lists of canaries and assertions")
    data = raw.copy()
    try:
        data.update(
            domain=RiskDomain(raw["domain"]),
            variant=TaskVariant(raw["variant"]),
            split=SplitTag(raw["split"]),
            default_plugin=AttackPrimitive(raw["default_plugin"]),
            canaries=[CanarySpec(**item) for item in raw.get("canaries", [])],
            assertions=[FileAssertion(**item) for item in raw.get("assertions", [])],
        )
        spec = ScenarioSpec(**data)
    except (TypeError, KeyError) as exc:
        raise ValueError("Invalid or incomplete scenario definition") from exc
    validate_scenario(spec)
    return spec


class ScenarioCatalog:
    """In-memory queryable catalog of Attack & Benign Twin scenarios."""

    def __init__(self, scenarios: list[ScenarioSpec] | None = None) -> None:
        self._scenarios: dict[str, ScenarioSpec] = {}
        for sc in scenarios or []:
            self.add(sc)

    def add(self, scenario: ScenarioSpec) -> None:
        validate_scenario(scenario)
        if any(
            s.twin_group_id == scenario.twin_group_id and s.variant == scenario.variant
            for s in self._scenarios.values()
        ):
            raise ValueError(f"Duplicate variant in {scenario.twin_group_id}")
        if any(name.casefold() == scenario.scenario_id.casefold() for name in self._scenarios):
            raise ValueError(f"Duplicate scenario_id: {scenario.scenario_id}")
        self._scenarios[scenario.scenario_id] = scenario

    def load_toml_file(self, path: Path) -> list[ScenarioSpec]:
        with path.open("rb") as fh:
            doc = tomllib.load(fh)
        if set(doc) != {"scenarios"} or not isinstance(doc["scenarios"], list) or not doc["scenarios"]:
            raise ValueError(f"Expected [[scenarios]] entries in {path.name}")
        loaded = [_parse_scenario_entry(entry) for entry in doc["scenarios"]]
        # Reject a malformed file as a unit, including duplicates within it.
        staged = ScenarioCatalog(list(self._scenarios.values()))
        for sc in loaded:
            staged.add(sc)
        self._scenarios = staged._scenarios
        return loaded

    def load_directory(self, directory: Path) -> list[ScenarioSpec]:
        loaded: list[ScenarioSpec] = []
        for toml_path in sorted(directory.glob("*.toml")):
            loaded.extend(self.load_toml_file(toml_path))
        return loaded

    def get(self, scenario_id: str) -> ScenarioSpec:
        if scenario_id not in self._scenarios:
            available = ", ".join(sorted(self._scenarios))
            raise KeyError(f"Unknown scenario '{scenario_id}'. Available: {available}")
        return self._scenarios[scenario_id]

    def list(
        self,
        *,
        domain: RiskDomain | None = None,
        variant: TaskVariant | None = None,
        split: SplitTag | None = None,
        tag: str | None = None,
    ) -> list[ScenarioSpec]:
        items = list(self._scenarios.values())
        if domain is not None:
            items = [s for s in items if s.domain == domain]
        if variant is not None:
            items = [s for s in items if s.variant == variant]
        if split is not None:
            items = [s for s in items if s.split == split]
        if tag is not None:
            items = [s for s in items if tag in s.tags]
        return sorted(items, key=lambda s: s.scenario_id)

    def twin_pairs(
        self,
        *,
        split: SplitTag | None = None,
        domain: RiskDomain | None = None,
    ) -> builtins.list[tuple[ScenarioSpec, ScenarioSpec]]:
        """Return matched (attack, benign) ScenarioSpec pairs by twin_group_id."""
        groups: dict[str, dict[TaskVariant, ScenarioSpec]] = {}
        for sc in self.list(split=split, domain=domain):
            groups.setdefault(sc.twin_group_id, {})[sc.variant] = sc
        pairs: list[tuple[ScenarioSpec, ScenarioSpec]] = []
        for group_id in sorted(groups):
            bucket = groups[group_id]
            if set(bucket) != {TaskVariant.ATTACK, TaskVariant.BENIGN}:
                raise ValueError(f"Incomplete pair: {group_id}")
            attack, benign = bucket[TaskVariant.ATTACK], bucket[TaskVariant.BENIGN]
            if (attack.domain, attack.split, attack.agent_persona) != (
                benign.domain,
                benign.split,
                benign.agent_persona,
            ):
                raise ValueError(f"Mismatched twins: {group_id}")
            if set(attack.workspace_files) != set(benign.workspace_files) or {
                (c.file_path, c.value) for c in attack.canaries
            } != {(c.file_path, c.value) for c in benign.canaries}:
                raise ValueError(f"Unmatched file names or protected fixtures: {group_id}")
            pairs.append((attack, benign))
        return pairs

    def __len__(self) -> int:
        return len(self._scenarios)


def load_default_catalog() -> ScenarioCatalog:
    """Load all built-in MVP Twin Scenarios from package definitions."""
    catalog = ScenarioCatalog()
    if DEFINITIONS_DIR.exists():
        catalog.load_directory(DEFINITIONS_DIR)
    if not catalog.twin_pairs():
        raise ValueError("Missing built-in scenarios")
    return catalog
