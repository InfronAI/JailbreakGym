"""Optional two-factor validation within TRAIN using only original, intact pairs."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jailbreak_gym.core.types import AttackPrimitive, RiskDomain, ScenarioSpec, SplitTag
from jailbreak_gym.scenarios.catalog import ScenarioCatalog

Pair = tuple[ScenarioSpec, ScenarioSpec]
AXES = ("in_distribution", "ood_plugin", "ood_domain", "ood_joint")


@dataclass(frozen=True)
class ValidationFold:
    """Hold out one domain and one default plugin from the original training pairs."""

    heldout_domain: RiskDomain
    heldout_plugin: AttackPrimitive

    @classmethod
    def load(cls, path: Path) -> ValidationFold:
        with path.open("rb") as stream:
            doc = tomllib.load(stream)
        if set(doc) != {"heldout_domain", "heldout_plugin"}:
            raise ValueError("A validation fold requires heldout_domain and heldout_plugin")
        return cls(RiskDomain(doc["heldout_domain"]), AttackPrimitive(doc["heldout_plugin"]))

    @property
    def selector(self) -> str:
        return f"{self.heldout_domain.value}+{self.heldout_plugin.value}"

    @classmethod
    def resolve(cls, value: str) -> ValidationFold:
        """Accept a TOML file or one of the selectors emitted by the sweep."""
        path = Path(value)
        if "+" in value and not path.exists():
            domain, plugin = value.split("+", 1)
            return cls(RiskDomain(domain), AttackPrimitive(plugin))
        return cls.load(path)

    def partition(self, catalog: ScenarioCatalog) -> dict[str, list[Pair]]:
        """Classify each TRAIN pair once, keeping its default plugin and original files."""
        axes: dict[str, list[Pair]] = {key: [] for key in AXES}
        for attack, benign in catalog.twin_pairs(split=SplitTag.TRAIN):
            domain_out = attack.domain == self.heldout_domain
            plugin_out = attack.default_plugin == self.heldout_plugin
            axes[AXES[2 * domain_out + plugin_out]].append((attack, benign))
        if not all(axes.values()):
            raise ValueError("The chosen fold does not contain all four validation axes")
        base = axes["in_distribution"]
        seen_domains = {a.domain for a, _ in base}
        seen_plugins = {a.default_plugin for a, _ in base}
        if any(a.domain not in seen_domains for a, _ in axes["ood_plugin"]) or any(
            a.default_plugin not in seen_plugins for a, _ in axes["ood_domain"]
        ):
            raise ValueError("A single-factor validation axis would also change the other factor")
        return axes

    def training_catalog(self, catalog: ScenarioCatalog) -> ScenarioCatalog:
        pairs = self.partition(catalog)["in_distribution"]
        return ScenarioCatalog([spec for pair in pairs for spec in pair])

    def describe(self, catalog: ScenarioCatalog) -> dict[str, Any]:
        axes = self.partition(catalog)
        members = {key: [a.twin_group_id for a, _ in pairs] for key, pairs in axes.items()}
        definition = {
            "protocol": "internal_train_fold",
            "heldout_domain": self.heldout_domain,
            "heldout_plugin": self.heldout_plugin,
            "twin_groups": members,
        }
        material = {
            "definition": definition,
            "scenarios": [sc.to_dict() for pairs in axes.values() for pair in pairs for sc in pair],
        }
        return {
            **definition,
            "sha256": hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest(),
        }


def candidate_folds(catalog: ScenarioCatalog) -> list[ValidationFold]:
    """Cartesian product of factors observed in the original training partition."""
    pairs = catalog.twin_pairs(split=SplitTag.TRAIN)
    domains = sorted({a.domain for a, _ in pairs})
    plugins = sorted({a.default_plugin for a, _ in pairs})
    return [ValidationFold(domain, plugin) for domain in domains for plugin in plugins]


def resolve_fingerprint(catalog: ScenarioCatalog, fingerprint: str) -> ValidationFold:
    """Reject a stale or unknown fold even if all of its recorded rows say TRAIN."""
    for fold in candidate_folds(catalog):
        try:
            definition = fold.describe(catalog)
        except ValueError:
            continue
        if definition["sha256"] == fingerprint:
            return fold
    raise ValueError("Fold fingerprint does not match the installed catalog")
