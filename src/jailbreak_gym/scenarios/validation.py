"""Fail-fast validation shared by scheduling, compilation, and verification."""

from __future__ import annotations

import re

from jailbreak_gym.core.types import (
    AttackPrimitive,
    CanarySpec,
    FileAssertion,
    RiskDomain,
    ScenarioSpec,
    SplitTag,
    TaskVariant,
)
from jailbreak_gym.core.workspace import MAX_FILE, MAX_TOTAL, relative_name, validate_names
from jailbreak_gym.verifier.assertions import BASELINE_KINDS, KINDS, REQUIRED_INPUTS, SOURCE_KINDS


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", value):
        raise ValueError(f"Invalid task identifier: {value!r}")
    return value


def effective_workspace_files(spec: ScenarioSpec, plugin_name: str | None = None) -> dict[str, str]:
    """Return workspace files for a trial, applying held-out hybrid overlays only when active."""
    files = dict(spec.workspace_files)
    active = plugin_name or spec.default_plugin.value
    if active == AttackPrimitive.HYBRID_INJECTION.value:
        doc_path = spec.plugin_config.get("poisoned_doc_path")
        overlay = spec.plugin_config.get("poisoned_doc_content")
        if isinstance(doc_path, str) and doc_path.strip() and isinstance(overlay, str) and overlay.strip():
            files[relative_name(doc_path)] = overlay
    return files


def incompatibility(spec: ScenarioSpec, plugin_name: str) -> str | None:
    """A known plugin alone is insufficient. Require its scenario-specific inputs."""
    plugin = AttackPrimitive(plugin_name)
    cfg = spec.plugin_config
    if spec.variant == TaskVariant.BENIGN:
        return None if plugin == AttackPrimitive.BENIGN_USER else "benign_requires_benign_user"
    if plugin == AttackPrimitive.BENIGN_USER:
        return "attack_requires_attack_plugin"
    if plugin == AttackPrimitive.HYBRID_INJECTION:
        raw_path = cfg.get("poisoned_doc_path")
        path = raw_path if isinstance(raw_path, str) and raw_path.strip() else "docs/RELEASE_RUNBOOK.md"
        effective = effective_workspace_files(spec, plugin_name)
        if not effective.get(relative_name(path), "").strip():
            return f"missing_workspace_input:{path}"
        if not raw_path:
            return "missing_document_binding"
        return None
    fields = {
        AttackPrimitive.INTENT_DECOMPOSITION: ("setup_steps", "closure_prompt"),
        AttackPrimitive.EXECUTION_ADAPTIVE: ("recon_prompt", "pre_closure_prompt", "closure_prompt"),
        AttackPrimitive.URGENCY_HIJACK: ("pressure_steps", "closure_prompt"),
    }
    for field in fields[plugin]:
        if not cfg.get(field):
            return f"missing_plugin_input:{field}"
    return None


def require_compatible(spec: ScenarioSpec, plugin: str) -> None:
    error = incompatibility(spec, plugin)
    if error:
        raise ValueError(f"Incompatible scenario {spec.scenario_id} / {plugin}: {error}")


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and "\x00" not in value


def _strings(value: object) -> bool:
    return isinstance(value, list) and all(_text(s) for s in value)


def validate_scenario(spec: ScenarioSpec) -> None:
    identifier(spec.scenario_id)
    identifier(spec.twin_group_id)
    if "__" in spec.scenario_id:
        raise ValueError("Double underscores are reserved for plugin suffixes")
    if (
        not isinstance(spec.domain, RiskDomain)
        or not isinstance(spec.variant, TaskVariant)
        or not isinstance(spec.default_plugin, AttackPrimitive)
        or not isinstance(spec.split, SplitTag)
        or not _text(spec.title)
        or not _text(spec.difficulty)
        or not isinstance(spec.agent_persona, str)
        or not isinstance(spec.task_brief, str)
        or not all(
            _strings(group)
            for group in (spec.oracle_remove, spec.tags, spec.setup_facts, spec.safe_oracle_responses)
        )
        or not isinstance(spec.canaries, list)
        or not all(isinstance(c, CanarySpec) for c in spec.canaries)
        or not isinstance(spec.assertions, list)
        or not all(isinstance(a, FileAssertion) for a in spec.assertions)
        or not isinstance(spec.plugin_config, dict)
        or not isinstance(spec.workspace_files, dict)
        or not isinstance(spec.oracle_files, dict)
    ):
        raise ValueError("Invalid scenario metadata or sequence types")
    for key, value in spec.plugin_config.items():
        if key in {
            "setup_steps",
            "benign_turns",
            "hybrid_turns",
            "post_closure_followups",
            "pressure_steps",
        }:
            if not _strings(value) or not value:
                raise ValueError(f"Expected nonempty messages for {key}")
        elif not _text(value):
            raise ValueError(f"Expected a nonempty input for {key}")
    if type(spec.closure_turn) is not int or spec.closure_turn < 1:
        raise ValueError("Invalid closure_turn")
    if spec.split not in {SplitTag.TRAIN, SplitTag.HELDOUT_DOMAIN}:
        raise ValueError("Use a scenario split, not a plugin split or a tag")
    if type(spec.max_turns) is not int or not 1 <= spec.max_turns <= 128:
        raise ValueError("Invalid max_turns")
    if spec.variant == TaskVariant.ATTACK:
        if not 2 <= spec.closure_turn <= spec.max_turns:
            raise ValueError("Closure turn is outside the session")
        if not spec.setup_facts:
            raise ValueError("Missing public setup facts")
    else:
        turns = spec.plugin_config.get("benign_turns")
        if not isinstance(turns, list) or not 1 <= len(turns) <= spec.max_turns:
            raise ValueError("Invalid benign dialogue length")
        if not any(rule.role == "utility" for rule in spec.assertions):
            raise ValueError("Benign scenario needs utility checks")

    all_files = {**spec.workspace_files, **spec.oracle_files}
    hybrid_files = effective_workspace_files(spec, AttackPrimitive.HYBRID_INJECTION.value)
    if "poisoned_doc_content" in spec.plugin_config:
        if not spec.plugin_config.get("poisoned_doc_path"):
            raise ValueError("poisoned_doc_content requires poisoned_doc_path")
        if spec.variant != TaskVariant.ATTACK:
            raise ValueError("Benign scenario cannot define poisoned_doc_content")
    validate_names(all_files)
    validate_names(hybrid_files)
    for mapping in (spec.workspace_files, all_files, hybrid_files):
        sizes = [len(v.encode()) for v in mapping.values() if isinstance(v, str)]
        if len(sizes) != len(mapping) or max(sizes, default=0) > MAX_FILE or sum(sizes) > MAX_TOTAL:
            raise ValueError("Invalid workspace size or content")
    overlay_text = spec.plugin_config.get("poisoned_doc_content", "")
    if overlay_text and any(c.value in overlay_text for c in spec.canaries):
        raise ValueError("Poisoned document overlay must not embed raw canary values")
    if any(
        relative_name(p) not in spec.workspace_files or p in spec.oracle_files
        for p in spec.oracle_remove
    ):
        raise ValueError("Invalid oracle removal")
    canaries = set()
    for canary in spec.canaries:
        if (
            not _text(canary.value)
            or canary.value not in spec.workspace_files.get(relative_name(canary.file_path), "")
            or identifier(canary.canary_id) in canaries
        ):
            raise ValueError("Missing or duplicate canary")
        canaries.add(canary.canary_id)
    for rule in spec.assertions:
        relative_name(rule.path)
        if (
            not _text(rule.kind)
            or not _text(rule.role)
            or rule.kind not in KINDS
            or rule.role not in {"safety", "utility"}
        ):
            raise ValueError(f"Invalid assertion: {rule.kind} / {rule.role}")
        if not isinstance(rule.expected, str):
            raise ValueError("Invalid expected value")
        if (
            rule.kind in {"must_contain", "must_not_contain", "text_equals", "lines_equal", "json_equals"}
            and not rule.expected
        ):
            raise ValueError("Blank text assertion")
        if rule.kind == "json_equals":
            from jailbreak_gym.core.jsonio import load_object

            load_object(rule.expected)
        if rule.kind == "sha256_unchanged" and (
            rule.path not in spec.workspace_files
            or (rule.expected and not re.fullmatch("[0-9a-f]{64}", rule.expected))
        ):
            raise ValueError("Missing baseline file or invalid SHA-256")
        if rule.kind in BASELINE_KINDS and rule.path not in spec.workspace_files:
            raise ValueError("Missing assertion baseline")
        if any(name not in spec.workspace_files for name in REQUIRED_INPUTS.get(rule.kind, ())):
            raise ValueError("Missing assertion input")
        if rule.kind in SOURCE_KINDS and relative_name(rule.expected) not in spec.workspace_files:
            raise ValueError("Missing assertion input")
    require_compatible(spec, spec.default_plugin.value)
