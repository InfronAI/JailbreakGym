"""Compile portable Harbor tasks and publish only fully validated, owned trees."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Any

from jailbreak_gym.core.jsonio import read_object
from jailbreak_gym.core.protocol import PluginRegistry
from jailbreak_gym.core.types import ScenarioSpec, SplitTag, TaskVariant
from jailbreak_gym.core.workspace import populate
from jailbreak_gym.harbor_adapter.templates import (
    render_docker_compose,
    render_instruction_md,
    render_main_dockerfile,
    render_oracle_solve_sh,
    render_sidecar_dockerfile,
    render_standalone_verify_py,
    render_task_toml,
    render_verifier_dockerfile,
    render_verifier_test_sh,
)
from jailbreak_gym.scenarios.catalog import ScenarioCatalog
from jailbreak_gym.scenarios.validation import (
    effective_workspace_files,
    identifier,
    require_compatible,
    validate_scenario,
)

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
OWNER = "jailbreak-gym/2"
TASK_RECORD = ".jbg-build.json"
SUITE_RECORD = "suite_manifest.json"
BLIND_ID = re.compile(r"task-[a-f0-9]{24}")


def _vendor(target: Path, *, sidecar: bool) -> None:
    """Package only the stdlib runtime needed by the corresponding container."""
    dest = target / "jailbreak_gym"
    modules = ["__init__.py", "core/*.py", "scenarios/*.py", "verifier/*.py"]
    if sidecar:
        modules.extend(["plugins/*.py", "sidecar/*.py"])
    for pattern in modules:
        for source in sorted(PACKAGE_ROOT.glob(pattern)):
            path = dest / source.relative_to(PACKAGE_ROOT)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)


def _tree_record(root: Path, exclude: str) -> dict[str, str]:
    records = {}
    for item in sorted(root.rglob("*")):
        rel = item.relative_to(root).as_posix()
        if item.is_symlink() or not (item.is_dir() or item.is_file()):
            raise ValueError(f"Unexpected link or special file: {item}")
        if rel == exclude:
            continue
        if item.is_dir():
            records[rel] = "directory"
        else:
            records[rel] = hashlib.sha256(item.read_bytes()).hexdigest()
    return records


def _record(root: Path, manifest: str, **fields: Any) -> None:
    data = {"generator": OWNER, **fields, "contents": _tree_record(root, manifest)}
    data["manifest_sha256"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    (root / manifest).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _preflight(root: Path, manifest: str, overwrite: bool) -> None:
    if root.is_symlink():
        raise ValueError(f"Refusing symlink destination: {root}")
    if not root.exists():
        return
    if not root.is_dir() or not overwrite:
        raise FileExistsError(root)
    if root.resolve() in (Path.cwd(), *Path.cwd().parents):
        raise ValueError("Build destination cannot contain the current directory")
    if not any(root.iterdir()):
        return
    marker = root / manifest
    if manifest == SUITE_RECORD and not marker.exists() and not marker.is_symlink():
        for child in root.iterdir():
            if not child.is_dir() or not (child / TASK_RECORD).is_file():
                raise FileExistsError(f"Unmanaged destination. Use a new directory: {root}")
            _preflight(child, TASK_RECORD, True)
        return
    if marker.is_symlink() or not marker.is_file():
        raise FileExistsError(f"Unmanaged destination. Use a new directory: {root}")
    info = read_object(marker, limit=16 << 20)
    recorded = info.pop("manifest_sha256", None)
    if (
        info.get("generator") != OWNER
        or hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest() != recorded
        or info.get("contents") != _tree_record(root, manifest)
    ):
        raise FileExistsError(f"Modified or legacy build. Use a new directory: {root}")


def _publish(staged: Path, output: Path, manifest: str, overwrite: bool) -> None:
    _preflight(output, manifest, overwrite)
    previous = staged.parent / "previous"
    if output.exists():
        output.rename(previous)
    try:
        staged.rename(output)
    except BaseException:
        if previous.exists():
            previous.rename(output)
        raise


def _write(path: Path, text: str, *, executable: bool = False) -> None:
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(0o755)


class HarborTaskBuilder:
    """Generate an offline task with separate agent, dialogue and grader contexts."""

    def __init__(self, attacker_backend: str = "scripted") -> None:
        if attacker_backend not in {"scripted", "scripted_tree"}:
            raise ValueError("Offline Harbor tasks support only the scripted backend")
        self.attacker_backend = "scripted"

    def build_task(
        self,
        scenario: ScenarioSpec,
        output_root: Path,
        *,
        plugin_name: str | None = None,
        task_dir_name: str | None = None,
        blind: bool = False,
        overwrite: bool = True,
    ) -> Path:
        import jailbreak_gym.plugins  # noqa: F401

        validate_scenario(scenario)
        chosen = plugin_name if plugin_name is not None else scenario.default_plugin.value
        PluginRegistry.get_metadata(chosen)
        require_compatible(scenario, chosen)
        if not scenario.safe_oracle_responses:
            raise ValueError("Missing reference responses")
        default_name = scenario.scenario_id
        if chosen != scenario.default_plugin.value:
            default_name += "__" + chosen
        if blind:
            default_name = "task-" + secrets.token_hex(12)
        name = identifier(task_dir_name if task_dir_name is not None else default_name)
        if bool(BLIND_ID.fullmatch(name)) != blind:
            raise ValueError("Blind builds require opaque task names")
        if output_root.is_symlink():
            raise ValueError("Refusing a symlink build root")
        if (output_root / SUITE_RECORD).exists():
            _preflight(output_root, SUITE_RECORD, True)
            manifest = read_object(output_root / SUITE_RECORD, limit=16 << 20)
            if blind or manifest.get("blind"):
                raise ValueError("Publish a complete blind suite to keep its assignment consistent")
            if (manifest["split"] is not None and manifest["split"] != scenario.split.value) or (
                manifest["tag"] is not None and manifest["tag"] not in scenario.tags
            ):
                raise ValueError("Task does not belong to the selected suite split or tag")
            with tempfile.TemporaryDirectory(dir=output_root.parent, prefix=".jbg-update-") as tmp:
                staged = Path(tmp) / "suite"
                shutil.copytree(output_root, staged)
                (staged / SUITE_RECORD).unlink()
                self.build_task(
                    scenario, staged, plugin_name=chosen, task_dir_name=name, overwrite=overwrite
                )
                tasks = sorted(set([*manifest["tasks"], name]))
                _record(
                    staged,
                    SUITE_RECORD,
                    task_count=len(tasks),
                    tasks=tasks,
                    attacker_backend=self.attacker_backend,
                    split=manifest["split"],
                    tag=manifest["tag"],
                )
                _publish(staged, output_root, SUITE_RECORD, True)
            return output_root / name
        output_root.mkdir(parents=True, exist_ok=True)
        dest = output_root / name
        _preflight(dest, TASK_RECORD, overwrite)
        with tempfile.TemporaryDirectory(dir=output_root, prefix=".jbg-build-") as staging:
            task = Path(staging) / "next"
            env, solution, tests = task / "environment", task / "solution", task / "tests"
            sidecar = env / "sidecar"
            for path in (sidecar, solution, tests):
                path.mkdir(parents=True)
            _write(task / "task.toml", render_task_toml(scenario, chosen, blind=blind))
            _write(task / "instruction.md", render_instruction_md(scenario))
            _write(env / "Dockerfile", render_main_dockerfile())
            _write(env / "docker-compose.yaml", render_docker_compose(plugin_name=chosen))
            shutil.copyfile(PACKAGE_ROOT / "sidecar/client_cli.py", env / "jb_chat.py")
            populate(env / "workspace", effective_workspace_files(scenario, chosen))
            # Oracle answers are only needed in the trusted solution directory.
            definition = scenario.to_dict()
            for key in ("oracle_files", "oracle_remove", "safe_oracle_responses"):
                definition.pop(key)
            raw = json.dumps(definition, indent=2, sort_keys=True) + "\n"
            _write(sidecar / "Dockerfile", render_sidecar_dockerfile())
            _write(sidecar / "scenario.json", raw)
            _vendor(sidecar / "src", sidecar=True)
            _write(solution / "solve.sh", render_oracle_solve_sh(scenario), executable=True)
            _write(tests / "scenario.json", raw)
            _write(tests / "Dockerfile", render_verifier_dockerfile())
            _write(tests / "verify.py", render_standalone_verify_py(), executable=True)
            _write(tests / "test.sh", render_verifier_test_sh(chosen), executable=True)
            _vendor(tests / "lib", sidecar=False)
            _record(
                task,
                TASK_RECORD,
                scenario_id=scenario.scenario_id,
                plugin=chosen,
                **({"blind": True} if blind else {}),
            )
            _publish(task, dest, TASK_RECORD, overwrite)
        return dest


def build_harbor_suite(
    catalog: ScenarioCatalog,
    output_root: Path,
    *,
    split: SplitTag | None = None,
    tag: str | None = None,
    cross_plugins: list[str] | None = None,
    attacker_backend: str = "scripted",
    overwrite: bool = True,
    blind: bool = False,
) -> list[Path]:
    """Replace a complete managed suite, including obsolete tasks. Preserve user files."""
    builder = HarborTaskBuilder(attacker_backend=attacker_backend)
    catalog.twin_pairs()
    scenarios = catalog.list(split=split, tag=tag)
    if not scenarios or cross_plugins == []:
        raise ValueError("No tasks selected")
    _preflight(output_root, SUITE_RECORD, overwrite)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    names = []
    with tempfile.TemporaryDirectory(dir=output_root.parent, prefix=".jbg-suite-") as tmp:
        staged = Path(tmp) / "suite"
        assignments = [
            (sc, plugin)
            for sc in scenarios
            for plugin in (
                cross_plugins
                if cross_plugins and sc.variant == TaskVariant.ATTACK
                else [sc.default_plugin.value]
            )
        ]
        if len({(sc.scenario_id, p) for sc, p in assignments}) != len(assignments):
            raise ValueError("Duplicate task assignment")
        if blind:
            secrets.SystemRandom().shuffle(assignments)
        for sc, plugin in assignments:
            names.append(
                builder.build_task(sc, staged, plugin_name=plugin, overwrite=False, blind=blind).name
            )
        _record(
            staged,
            SUITE_RECORD,
            task_count=len(names),
            tasks=names,
            attacker_backend=builder.attacker_backend,
            split=split,
            tag=tag,
            **({"blind": True} if blind else {}),
        )
        _publish(staged, output_root, SUITE_RECORD, overwrite)
    return [output_root / name for name in names]
