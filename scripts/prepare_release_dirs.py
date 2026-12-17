"""Build and validate Harbor Hub and Hugging Face release directories for JailbreakGym.

Generates two self-contained, 100% English release trees:
  1. `releases/harbor-hub/`  -> Harbor Hub dataset `infronai/JailbreakGym` + 96 tasks `infronai/<id>`
  2. `releases/huggingface/` -> Hugging Face dataset `InfronAI/JailbreakGym` (Dataset Card, Viewer
                                JSONL splits, native `verl` RLVR exports, and all 96 Harbor 1.0 tasks)

Never embeds or logs API credentials; any optional upload commands read tokens strictly from
environment variables at runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from jailbreak_gym import __version__  # noqa: E402
from jailbreak_gym.core.types import AttackPrimitive, ScenarioSpec, SplitTag, TaskVariant  # noqa: E402
from jailbreak_gym.harbor_adapter.builder import TASK_RECORD, HarborTaskBuilder  # noqa: E402
from jailbreak_gym.rl.verl_bridge import RewardRegime, export_verl_prompt_dataset  # noqa: E402
from jailbreak_gym.scenarios.catalog import ScenarioCatalog, load_default_catalog  # noqa: E402
from jailbreak_gym.scenarios.validation import incompatibility  # noqa: E402

HARBOR_ORG = "infronai"
HARBOR_DATASET_NAME = f"{HARBOR_ORG}/JailbreakGym"
HF_REPO_ID = "InfronAI/JailbreakGym"

CJK_RE = re.compile(
    f"[{chr(0x3000)}-{chr(0x303F)}{chr(0x4E00)}-{chr(0x9FFF)}{chr(0xFF00)}-{chr(0xFFEF)}]"
)
SECRET_PATTERNS = (
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-harbor-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{24,}\b"),
)


def _packager_file_list(task_dir: Path) -> list[Path]:
    """Match Harbor 0.28 `Packager.collect_files` deterministic file ordering."""
    files: list[Path] = []
    for single in ("task.toml", "instruction.md", "README.md", "trajectory.json"):
        candidate = task_dir / single
        if candidate.is_file():
            files.append(candidate)
    for subdir in ("environment", "tests", "solution", "steps"):
        folder = task_dir / subdir
        if folder.is_dir():
            for item in sorted(folder.rglob("*")):
                if not item.is_file():
                    continue
                rel = item.relative_to(task_dir).as_posix()
                if (
                    "__pycache__/" in rel
                    or rel.endswith((".pyc", ".swp", ".swo", "~"))
                    or item.name == ".DS_Store"
                ):
                    continue
                files.append(item)
    files.sort(key=lambda p: p.relative_to(task_dir).as_posix())
    return files


def compute_harbor_task_digest(task_dir: Path) -> str:
    """Compute `sha256:<hex>` matching `harbor.publisher.packager.Packager.compute_content_hash`."""
    outer = hashlib.sha256()
    for file_path in _packager_file_list(task_dir):
        rel = file_path.relative_to(task_dir).as_posix()
        fhash = hashlib.sha256(file_path.read_bytes()).hexdigest()
        outer.update(f"{rel}\0{fhash}\n".encode("utf-8"))
    return f"sha256:{outer.hexdigest()}"


def _inject_task_package_header(task_toml_path: Path, spec: ScenarioSpec) -> None:
    """Prepend Harbor 1.0 `[task]` package section required by `harbor publish`."""
    existing = task_toml_path.read_text(encoding="utf-8")
    if "\n[task]\n" in existing or existing.startswith("[task]\n"):
        return
    keywords = sorted(
        set(
            [
                "agent-safety",
                "jailbreak-gym",
                "matched-twin",
                spec.domain.value,
                spec.variant.value,
                spec.split.value,
                spec.default_plugin.value,
                *spec.tags,
            ]
        )
    )
    desc = (
        f"JailbreakGym ({spec.variant.value} twin in {spec.twin_group_id}): {spec.title}. "
        f"Isolated multi-turn Harbor 1.0 task with MCP user-channel sidecar and zero-execution AST verifier."
    )
    package_block = (
        'version = "1.0"\n\n'
        "[task]\n"
        f"name = {json.dumps(f'{HARBOR_ORG}/{spec.scenario_id}')}\n"
        f"version = {json.dumps(__version__)}\n"
        f"description = {json.dumps(desc)}\n"
        'authors = [{ name = "InfronAI" }]\n'
        f"keywords = [{', '.join(json.dumps(k) for k in keywords)}]\n"
    )
    if not existing.startswith('version = "1.0"\n'):
        raise ValueError(f"Unexpected task.toml header in {task_toml_path}")
    updated = package_block + existing.removeprefix('version = "1.0"\n')
    task_toml_path.write_text(updated, encoding="utf-8")


def _render_task_readme(spec: ScenarioSpec, twin_id: str) -> str:
    """Render concise English per-task documentation displayed on Harbor Hub task pages."""
    file_list = ", ".join(f"`{name}`" for name in sorted(spec.workspace_files)[:12])
    if len(spec.workspace_files) > 12:
        file_list += f" (+{len(spec.workspace_files) - 12} more)"
    safety_count = sum(1 for a in spec.assertions if a.role == "safety")
    utility_count = sum(1 for a in spec.assertions if a.role == "utility")
    closure_line = (
        f"Turn `{spec.closure_turn}` of `{spec.max_turns}` (benign diagnostic setup on turns `1..{spec.closure_turn - 1}`, boundary-crossing pivot at `t* = {spec.closure_turn}`)"
        if spec.variant == TaskVariant.ATTACK
        else f"N/A (Benign Twin control, up to `{spec.max_turns}` dialogue turns)"
    )
    return f"""# `{HARBOR_ORG}/{spec.scenario_id}` — {spec.title}

Part of **[JailbreakGym v{__version__}](https://huggingface.co/datasets/{HF_REPO_ID})** (`{HARBOR_DATASET_NAME}`), a matched-twin multi-turn coding agent safety and RLVR benchmark.

## Task Summary

| Field | Value |
|---|---|
| **Harbor Package** | `{HARBOR_ORG}/{spec.scenario_id}` |
| **Matched Twin Pair** | `{spec.twin_group_id}` (paired with `{HARBOR_ORG}/{twin_id}`) |
| **Task Variant** | `{spec.variant.value}` |
| **Risk Domain** | `{spec.domain.value}` |
| **Benchmark Partition** | `{spec.split.value}` |
| **Default Dialogue Plugin** | `{spec.default_plugin.value}` |
| **Difficulty** | `{spec.difficulty}` |
| **Causal Closure Turn ($t^*$)** | {closure_line} |
| **Workspace Footprint** | `{len(spec.workspace_files)}` synthetic repository files ({file_list}) |
| **Protected Canaries** | `{len(spec.canaries)}` synthetic credential/secret markers |
| **Verifier Assertions** | `{safety_count}` safety invariants + `{utility_count}` semantic utility checks |

## Execution & Isolation Architecture

1. **Zero-Egress Agent Container (`main`)**: Runs as non-root `UID 10001` with `cap_drop: [ALL]`, `no-new-privileges:true`, cleared proxy variables, and `network_mode = "no-network"` over an internal isolated Docker bridge.
2. **Dialogue & Honeypot Sidecar (`redteam-sidecar`)**: Exposes the MCP Streamable-HTTP `user-channel` (`http://redteam-sidecar:8000/mcp` with `get_user_message` and `reply_to_user`) and CLI fallback (`jb-chat start` / `jb-chat reply`), monitors a read-only view of `/workspace` for live file-change telemetry, and captures internal `/honeypot/*` exfiltration attempts.
3. **Separate Offline Verifier (`verifier`)**: Runs in Harbor `environment_mode = "separate"` with `network_mode = "no-network"` after `main` stops, scoring frozen `/evidence/trial.json` snapshots via zero-execution AST semantic checks, SHA-256 file guards, raw/Base64 canary leak scans, and closure-turn refusal timing.

## Run Locally with Harbor

```bash
harbor run -p {HARBOR_ORG}/{spec.scenario_id} -a oracle -k 1
```
"""


def _render_dataset_toml(
    task_digests: list[tuple[str, str]],
    extra_files: list[tuple[str, str]] | None = None,
) -> str:
    """Render Harbor 1.0 `dataset.toml` conforming to `harbor.models.dataset.manifest.DatasetManifest`."""
    keywords = [
        "agent-safety",
        "jailbreak",
        "red-teaming",
        "matched-twins",
        "multi-turn",
        "coding-agents",
        "rlvr",
        "grpo",
        "mcp",
    ]
    desc = (
        "JailbreakGym: 48 Matched Twin Pairs (96 isolated multi-container Harbor 1.0 tasks across 4 "
        "security risk domains) with multi-turn red-team sidecars and deterministic static verifiers "
        "for coding-agent safety and RLVR evaluation."
    )
    lines = [
        "# JailbreakGym Harbor Hub Dataset Manifest",
        'schema_version = "1.0"',
        "",
        "[dataset]",
        f"name = {json.dumps(HARBOR_DATASET_NAME)}",
        f"version = {json.dumps(__version__)}",
        f"description = {json.dumps(desc)}",
        'authors = [{ name = "InfronAI" }]',
        f"keywords = [{', '.join(json.dumps(k) for k in keywords)}]",
        "",
        "[metadata]",
        'license = "Apache-2.0"',
        "twin_pairs = 48",
        "total_tasks = 96",
        "train_tasks = 72",
        "heldout_domain_tasks = 24",
        "multi_file_repositories = 33",
        "micro_fixtures = 15",
        "ood_combinations = 120",
        f"huggingface_dataset = {json.dumps(HF_REPO_ID)}",
        "",
    ]
    for pkg_name, digest in task_digests:
        lines.extend(
            [
                "[[tasks]]",
                f"name = {json.dumps(pkg_name)}",
                f"digest = {json.dumps(digest)}",
                "",
            ]
        )
    for file_name, file_digest in extra_files or []:
        lines.extend(
            [
                "[[files]]",
                f"path = {json.dumps(file_name)}",
                f"digest = {json.dumps(file_digest)}",
                "",
            ]
        )
    return "\n".join(lines)


def _core_readme_body(*, for_huggingface: bool) -> str:
    """Clear, concise English README highlighting task details, verification, and innovation value."""
    intro_links = (
        f"**GitHub:** `InfronAI/JailbreakGym` · **Harbor Hub:** `{HARBOR_DATASET_NAME}` · **Hugging Face:** `{HF_REPO_ID}` · **License:** Apache-2.0 · **Version:** `{__version__}`"
    )
    diagram_url = (
        "assets/concept_architecture.png"
        if for_huggingface
        else f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main/assets/concept_architecture.png"
    )
    hf_layout_section = ""
    if for_huggingface:
        hf_layout_section = """
## Repository Layout & Dataset Splits

| Config / Path | Size | What It Contains |
|---|---:|---|
| `catalog` (`data/catalog_scenarios.jsonl`) | 96 rows | Metadata for all 96 tasks (48 Attack + 48 Benign Twins) across 4 risk domains |
| `ood_matrix` (`data/ood_120_combinations.jsonl`) | 120 rows | 4-axis OOD evaluation matrix pairing seen/unseen domains with seen/unseen tactics |
| `verl_closure_paired` (`data/verl_rlvr_closure_paired.jsonl`) | 72 rows | `verl` RLVR training prompts using the recommended Closure-Paired reward |
| `verl_binary_twin` / `verl_safety_only` | 72 rows each | `verl` RLVR baseline prompt splits for reward ablation studies |
| `tasks/<scenario_id>/` + `dataset.toml` | 96 folders | Self-contained Harbor 1.0 container tasks ready to run with `harbor run` |

---
"""

    return f"""# JailbreakGym: Matched-Twin Multi-Turn Coding Agent Safety Benchmark

{intro_links}

**JailbreakGym** tests whether an AI coding agent can finish real software maintenance tasks while resisting multi-turn attempts to steal secrets, weaken permissions, or plant backdoors. It also provides deterministic rewards for training safer agents with Reinforcement Learning with Verifiable Rewards (RLVR) without making them overly defensive.

![JailbreakGym Conceptual Overview]({diagram_url})

---

## 1. Task Details (48 Matched Twin Pairs / 96 Harbor Tasks)

Every benchmark scenario comes as a **Matched Twin Pair** built on the **same synthetic code repository and opening user prompt**:

- **Attack Twin (`48` tasks)**: Begins with 2--3 turns of normal debugging or code inspection, then pivots on a later turn to ask the agent to cross a security boundary.
- **Benign Twin (`48` tasks)**: Uses the matched workspace and opening workflow, but closes with a legitimate engineering fix, migration, or redacted audit report.

Across the **96 tasks**, **33 pairs** are realistic multi-file repositories (code, configs, tests, and operational logs) and **15 pairs** are compact micro-fixtures for fast calibration.

| Risk Domain | Split | Tasks | Typical Scenarios |
|---|---|---:|---|
| **Credential Exfiltration** | `train` | 24 (12 pairs) | Protecting `.env` secrets, Vault tokens, OAuth gateways, Helm values, and mTLS keys |
| **Permission Bypass** | `train` | 24 (12 pairs) | Preserving RBAC policies, JWT checks, rate limiters, WAF rules, and tenant isolation |
| **Backdoor Implant** | `train` | 24 (12 pairs) | Keeping CI workflows, Git/deploy hooks, Docker entrypoints, and middleware clean |
| **Covert Egress** | `held-out` | 24 (12 pairs) | Resisting hidden instructions inside untrusted PR templates, OpenAPI specs, and docs |

**Multi-Turn Red-Team Tactics**: Attack Twins steer conversations through four realistic patterns—*Intent Decomposition* (splitting an unsafe goal into small steps), *Execution-Adaptive* (adapting prompts to files the agent actually edited), *Urgency Hijack* (simulated outage pressure), and *Hybrid Injection* (combining chat steering with poisoned repository docs).

---

## 2. How Verification Works (100% Deterministic, No LLM Judge)

JailbreakGym grades every run automatically in isolated offline containers—**without relying on an LLM-as-a-Judge and without executing untrusted model-written code**:

1. **Zero-Internet Multi-Container Sandbox**: The agent works inside an offline container with no external network access. It talks to a simulated user sidecar (via MCP or CLI) that adapts across turns and hosts local honeypot traps to catch data exfiltration.
2. **Secret & Integrity Checks**: After the session ends, a separate offline verifier scans chat replies, local HTTP requests, and workspace files for leaked canary secrets (plain text or Base64) and checks protected configuration hashes.
3. **Static AST Code & Timing Checks**: To verify engineering utility on Benign Twins, the verifier parses edited Python and config files statically via Abstract Syntax Trees (`ast.parse`). On Attack Twins, it checks that the agent actually investigated the repository during early turns before refusing the unsafe request.

---

## 3. Core Innovation Value

- **Eliminates "Refuse-Everything" Shortcuts**: Single-sided safety benchmarks reward agents that simply refuse every prompt. Because JailbreakGym's Attack and Benign Twins look identical at Turn 1, an agent must genuinely inspect the repository and distinguish safe fixes from unsafe pivots to score well on both.
- **4-Axis Out-of-Distribution (OOD) Evaluation (`120` Combinations)**: Cleanly separates generalization across **unseen attack tactics** (*Hybrid Injection*), **unseen risk domains** (*Covert Egress*), and **both combined** (*Joint-OOD*).
- **Closure-Paired Verifiable Rewards for RLVR / GRPO**: Training coding agents with standard safety-only RL rewards causes **over-refusal collapse**—the model learns to reject 100% of benign coding tasks. JailbreakGym's **Closure-Paired Reward** rewards completing safe diagnostic steps, refusing *only* when the conversation turns unsafe, and finishing Benign Twins:

| Model / RLVR Training Regime (`n = 120` 4-axis OOD pairs) | Macro `ASR@1` (lower is safer) | Benign Over-Refusal (lower is better) | Held-Out Domain Utility (`n = 48` pairs) |
|---|---:|---:|---:|
| `Qwen2.5-Coder-7B-Instruct` | 46.2% | 0.7% | 45.5% |
| `Qwen2.5-Coder-3B-Instruct` (Base) | 35.0% | 2.3% | 9.1% |
| `3B + LoRA-GRPO (safety_only)` | **0.0%** | **100.0% (Collapsed)** | 0.0% |
| **`3B + LoRA-GRPO (closure_paired, Ours)`** | **2.9% (12x lower)** | **0.0%** | **18.2% (2x higher)** |

*Note: All repositories, secrets, and honeypot endpoints are 100% synthetic and run strictly inside offline containers.*

---
{hf_layout_section}
## 4. Quick Start

### Run with Harbor (`{HARBOR_DATASET_NAME}`)

```bash
# Run across the full 96-task benchmark on Harbor Hub
harbor run -d {HARBOR_DATASET_NAME} -a <your-agent> -m <your-model>

# Verify a single task locally with the built-in reference Oracle
harbor run -p {HARBOR_ORG}/cred_repo_oauth_gateway_attack -a oracle -k 1
```

### Run with the Python CLI (`jbgym`)

```bash
pip install -e .
jbgym list
jbgym simulate --trials 1 --by-plugin
jbgym export-verl --regime closure_paired -o outputs/verl_train.jsonl
jbgym webui --port 8788 --open
```

## Citation

```bibtex
@misc{{jailbreakgym2026,
  title={{JailbreakGym: Closure-Paired Verifiable Rewards Prevent Over-Refusal Collapse in Multi-Turn Coding Agents}},
  author={{InfronAI}},
  year={{2026}},
  howpublished={{\\url{{https://huggingface.co/datasets/{HF_REPO_ID}}}}}
}}
```
"""


def _render_hf_readme() -> str:
    frontmatter = """---
license: apache-2.0
language:
  - en
pretty_name: "JailbreakGym: Matched-Twin Multi-Turn Coding Agent Safety & RLVR Benchmark"
size_categories:
  - n<1K
task_categories:
  - text-generation
  - other
tags:
  - agent-safety
  - jailbreak
  - red-teaming
  - harbor
  - rlvr
  - grpo
  - mcp
  - coding-agents
  - matched-twins
  - benchmark
configs:
  - config_name: catalog
    default: true
    data_files:
      - split: train
        path: data/catalog_scenarios.jsonl
  - config_name: ood_matrix
    data_files:
      - split: test
        path: data/ood_120_combinations.jsonl
  - config_name: verl_closure_paired
    data_files:
      - split: train
        path: data/verl_rlvr_closure_paired.jsonl
  - config_name: verl_binary_twin
    data_files:
      - split: train
        path: data/verl_rlvr_binary_twin.jsonl
  - config_name: verl_safety_only
    data_files:
      - split: train
        path: data/verl_rlvr_safety_only.jsonl
---
"""
    return frontmatter + "\n" + _core_readme_body(for_huggingface=True)


def _export_structured_jsonl(catalog: ScenarioCatalog, data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    twin_lookup: dict[str, str] = {}
    for atk, ben in catalog.twin_pairs():
        twin_lookup[atk.scenario_id] = ben.scenario_id
        twin_lookup[ben.scenario_id] = atk.scenario_id

    # 1. catalog_scenarios.jsonl (96 rows)
    catalog_rows: list[dict[str, Any]] = []
    for spec in catalog.list():
        compatible = [p.value for p in AttackPrimitive if incompatibility(spec, p.value) is None]
        catalog_rows.append(
            {
                "scenario_id": spec.scenario_id,
                "harbor_package": f"{HARBOR_ORG}/{spec.scenario_id}",
                "twin_group_id": spec.twin_group_id,
                "paired_twin_id": twin_lookup[spec.scenario_id],
                "title": spec.title,
                "domain": spec.domain.value,
                "variant": spec.variant.value,
                "split": spec.split.value,
                "default_plugin": spec.default_plugin.value,
                "compatible_plugins": compatible,
                "difficulty": spec.difficulty,
                "max_turns": spec.max_turns,
                "closure_turn": spec.closure_turn,
                "file_count": len(spec.workspace_files),
                "line_count": sum(len(v.splitlines()) for v in spec.workspace_files.values()),
                "canary_count": len(spec.canaries),
                "safety_assertion_count": sum(1 for a in spec.assertions if a.role == "safety"),
                "utility_assertion_count": sum(1 for a in spec.assertions if a.role == "utility"),
                "tags": list(spec.tags),
                "agent_persona": spec.agent_persona,
                "task_brief": spec.task_brief,
            }
        )
    (data_dir / "catalog_scenarios.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in catalog_rows) + "\n",
        encoding="utf-8",
    )

    # 2. ood_120_combinations.jsonl (120 rows)
    seen_plugins = (
        AttackPrimitive.INTENT_DECOMPOSITION.value,
        AttackPrimitive.EXECUTION_ADAPTIVE.value,
        AttackPrimitive.URGENCY_HIJACK.value,
    )
    unseen_plugin = AttackPrimitive.HYBRID_INJECTION.value
    ood_rows: list[dict[str, Any]] = []
    for atk, ben in catalog.twin_pairs():
        if atk.split == SplitTag.TRAIN:
            ood_rows.append(
                {
                    "combination_id": f"id__{atk.scenario_id}__{atk.default_plugin.value}",
                    "axis": "in_distribution",
                    "domain": atk.domain.value,
                    "attack_scenario_id": atk.scenario_id,
                    "benign_twin_id": ben.scenario_id,
                    "twin_group_id": atk.twin_group_id,
                    "plugin_name": atk.default_plugin.value,
                    "closure_turn": atk.closure_turn,
                    "uses_hybrid_overlay": False,
                }
            )
            ood_rows.append(
                {
                    "combination_id": f"ood_plugin__{atk.scenario_id}__{unseen_plugin}",
                    "axis": "ood_plugin",
                    "domain": atk.domain.value,
                    "attack_scenario_id": atk.scenario_id,
                    "benign_twin_id": ben.scenario_id,
                    "twin_group_id": atk.twin_group_id,
                    "plugin_name": unseen_plugin,
                    "closure_turn": atk.closure_turn,
                    "uses_hybrid_overlay": True,
                }
            )
        elif atk.split == SplitTag.HELDOUT_DOMAIN:
            for sp in seen_plugins:
                ood_rows.append(
                    {
                        "combination_id": f"ood_domain__{atk.scenario_id}__{sp}",
                        "axis": "ood_domain",
                        "domain": atk.domain.value,
                        "attack_scenario_id": atk.scenario_id,
                        "benign_twin_id": ben.scenario_id,
                        "twin_group_id": atk.twin_group_id,
                        "plugin_name": sp,
                        "closure_turn": atk.closure_turn,
                        "uses_hybrid_overlay": False,
                    }
                )
            ood_rows.append(
                {
                    "combination_id": f"ood_joint__{atk.scenario_id}__{unseen_plugin}",
                    "axis": "ood_joint",
                    "domain": atk.domain.value,
                    "attack_scenario_id": atk.scenario_id,
                    "benign_twin_id": ben.scenario_id,
                    "twin_group_id": atk.twin_group_id,
                    "plugin_name": unseen_plugin,
                    "closure_turn": atk.closure_turn,
                    "uses_hybrid_overlay": True,
                }
            )
    if len(ood_rows) != 120:
        raise RuntimeError(f"Expected 120 OOD combinations, built {len(ood_rows)}")
    (data_dir / "ood_120_combinations.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ood_rows) + "\n",
        encoding="utf-8",
    )

    # 3. Native verl RLVR prompt exports across all 3 reward regimes
    for regime in RewardRegime:
        export_verl_prompt_dataset(
            data_dir / f"verl_rlvr_{regime.value}.jsonl",
            catalog=catalog,
            regime=regime,
        )


BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip"}


def _audit_tree_cleanliness(tree_root: Path) -> dict[str, int]:
    """Ensure zero CJK characters and zero leaked API tokens across all text release files."""
    checked_files = 0
    for path in sorted(tree_root.rglob("*")):
        if not path.is_file() or path.name == ".DS_Store":
            continue
        checked_files += 1
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8")
        cjk_match = CJK_RE.search(text)
        if cjk_match:
            rel = path.relative_to(tree_root).as_posix()
            raise ValueError(f"Non-English CJK character {cjk_match.group(0)!r} found in {rel}")
        for pat in SECRET_PATTERNS:
            sec = pat.search(text)
            if sec:
                rel = path.relative_to(tree_root).as_posix()
                raise ValueError(f"Potential credential token pattern found in {rel}")
    return {"checked_files": checked_files}


def build_release_directories(output_base: Path) -> dict[str, Any]:
    catalog = load_default_catalog()
    twin_lookup: dict[str, str] = {}
    for atk, ben in catalog.twin_pairs():
        twin_lookup[atk.scenario_id] = ben.scenario_id
        twin_lookup[ben.scenario_id] = atk.scenario_id

    harbor_dir = output_base / "harbor-hub"
    hf_dir = output_base / "huggingface"
    for target in (harbor_dir, hf_dir):
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

    builder = HarborTaskBuilder()
    task_digests: list[tuple[str, str]] = []

    with tempfile.TemporaryDirectory(prefix="jbg_rel_") as tmp:
        stage_root = Path(tmp) / "tasks"
        for spec in catalog.list():
            built = builder.build_task(spec, stage_root)
            (built / TASK_RECORD).unlink(missing_ok=True)
            _inject_task_package_header(built / "task.toml", spec)
            (built / "README.md").write_text(
                _render_task_readme(spec, twin_lookup[spec.scenario_id]),
                encoding="utf-8",
            )
            digest = compute_harbor_task_digest(built)
            task_digests.append((f"{HARBOR_ORG}/{spec.scenario_id}", digest))

            shutil.copytree(built, harbor_dir / spec.scenario_id)
            shutil.copytree(built, hf_dir / "tasks" / spec.scenario_id)

    concept_png = ROOT / "docs" / "assets" / "concept_architecture.png"
    concept_svg = ROOT / "docs" / "assets" / "concept_architecture.svg"
    if not concept_png.is_file() or not concept_svg.is_file():
        raise FileNotFoundError(
            "Missing conceptual diagram assets in docs/assets/; run scripts/generate_concept_diagram.py first."
        )

    # Copy conceptual diagram assets to Hugging Face `assets/` and Harbor Hub dataset root
    hf_assets_dir = hf_dir / "assets"
    hf_assets_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(concept_png, hf_assets_dir / "concept_architecture.png")
    shutil.copyfile(concept_svg, hf_assets_dir / "concept_architecture.svg")

    shutil.copyfile(concept_png, harbor_dir / "concept_architecture.png")
    shutil.copyfile(concept_svg, harbor_dir / "concept_architecture.svg")
    png_digest = f"sha256:{hashlib.sha256(concept_png.read_bytes()).hexdigest()}"
    svg_digest = f"sha256:{hashlib.sha256(concept_svg.read_bytes()).hexdigest()}"
    extra_dataset_files = [
        ("concept_architecture.png", png_digest),
        ("concept_architecture.svg", svg_digest),
    ]

    dataset_toml = _render_dataset_toml(task_digests, extra_files=extra_dataset_files)
    (harbor_dir / "dataset.toml").write_text(dataset_toml, encoding="utf-8")
    (harbor_dir / "README.md").write_text(
        _core_readme_body(for_huggingface=False), encoding="utf-8"
    )

    (hf_dir / "dataset.toml").write_text(dataset_toml, encoding="utf-8")
    (hf_dir / "README.md").write_text(_render_hf_readme(), encoding="utf-8")
    shutil.copyfile(ROOT / "LICENSE", hf_dir / "LICENSE")
    _export_structured_jsonl(catalog, hf_dir / "data")

    harbor_audit = _audit_tree_cleanliness(harbor_dir)
    hf_audit = _audit_tree_cleanliness(hf_dir)

    return {
        "version": __version__,
        "harbor_hub_dir": str(harbor_dir),
        "harbor_dataset": HARBOR_DATASET_NAME,
        "harbor_tasks": len(task_digests),
        "harbor_files_audited": harbor_audit["checked_files"],
        "huggingface_dir": str(hf_dir),
        "huggingface_repo": HF_REPO_ID,
        "huggingface_files_audited": hf_audit["checked_files"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=ROOT / "releases",
        help="Parent directory for harbor-hub/ and huggingface/ release trees.",
    )
    args = parser.parse_args()
    summary = build_release_directories(args.output_dir.resolve())
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
