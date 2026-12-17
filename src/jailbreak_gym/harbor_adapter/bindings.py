"""Bind Harbor's local task locks to an independently selected managed build."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from jailbreak_gym.core.evidence import digest
from jailbreak_gym.core.jsonio import read_object
from jailbreak_gym.harbor_adapter.builder import BLIND_ID, SUITE_RECORD, TASK_RECORD, _preflight
from jailbreak_gym.scenarios.catalog import ScenarioCatalog
from jailbreak_gym.scenarios.validation import identifier, require_compatible

LIMIT = 16 << 20


@dataclass(frozen=True)
class TaskBinding:
    scenario_id: str
    plugin: str
    content_digest: str
    blind: bool


def _binding(task: Path, catalog: ScenarioCatalog) -> TaskBinding:
    _preflight(task, TASK_RECORD, True)
    record = read_object(task / TASK_RECORD, limit=LIMIT)
    spec = catalog.get(identifier(record["scenario_id"]))
    plugin = identifier(record["plugin"])
    require_compatible(spec, plugin)
    blind = record.get("blind", False)
    if type(blind) is not bool or blind != bool(BLIND_ID.fullmatch(task.name)):
        raise ValueError("Inconsistent blind task assignment")

    # Harbor 0.28 Packager hashes sorted path, NUL, hex SHA-256, LF. For
    # generated tasks its inputs are exactly the files in the validated
    # task manifest, excluding the manifest itself. Never read job-supplied paths.
    outer = hashlib.sha256()
    for name, checksum in sorted(record["contents"].items()):
        if checksum != "directory":
            outer.update(f"{name}\0{checksum}\n".encode())
    return TaskBinding(spec.scenario_id, plugin, "sha256:" + outer.hexdigest(), blind)


@dataclass(frozen=True)
class TaskIndex:
    tasks: dict[str, TaskBinding]

    @classmethod
    def read(cls, root: Path, catalog: ScenarioCatalog) -> TaskIndex:
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Select a managed task or suite directory")
        if (root / TASK_RECORD).is_file():
            return cls({root.name: _binding(root, catalog)})
        _preflight(root, SUITE_RECORD, True)
        tasks = {p.name: _binding(p, catalog) for p in sorted(root.iterdir()) if p.is_dir()}
        if not tasks or len({t.blind for t in tasks.values()}) != 1:
            raise ValueError("Expected a nonempty, consistently named suite")
        if len({(t.scenario_id, t.plugin) for t in tasks.values()}) != len(tasks):
            raise ValueError("Duplicate task assignment in suite")
        manifest = root / SUITE_RECORD
        if manifest.exists():
            info = read_object(manifest, limit=LIMIT)
            if (
                info.get("blind", False) is not next(iter(tasks.values())).blind
                or info.get("task_count") != len(tasks)
                or not isinstance(info.get("tasks"), list)
                or not all(isinstance(name, str) for name in info["tasks"])
                or sorted(info["tasks"]) != sorted(tasks)
            ):
                raise ValueError("Inconsistent suite assignments")
        return cls(tasks)

    def describe(self) -> dict[str, Any]:
        return {
            "mode": "managed_blind" if next(iter(self.tasks.values())).blind else "managed",
            "tasks": len(self.tasks),
            "sha256": digest({name: asdict(task) for name, task in self.tasks.items()}),
        }

    def check_plan(self, plan: list[Any], attempts: int | None = None) -> None:
        """Each assignment must have the same number of scheduled attempts."""
        counts: Counter[str] = Counter()
        for entry in plan:
            task = entry.get("task") if isinstance(entry, dict) else None
            if not isinstance(task, dict) or task.get("type") != "local":
                raise ValueError("Expected a local Harbor task lock")
            name = identifier(task.get("name", ""))
            binding = self.tasks.get(name)
            if binding is None or task.get("digest") != binding.content_digest:
                raise ValueError("Harbor task name or digest differs from the selected build")
            counts[name] += 1
        required = attempts if attempts is not None else len(plan) // len(self.tasks)
        if (
            type(required) is not int
            or required < 1
            or set(counts) != set(self.tasks)
            or set(counts.values()) != {required}
        ):
            raise ValueError(
                "Harbor schedule does not cover the selected build at the expected frequency"
            )
