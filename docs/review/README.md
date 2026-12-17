# JailbreakGym Initial Historical Assessment (0.1.0 Snapshot)

2026-12-12 · 0.1.0 Historical Snapshot · [Raw evidence summary](evidence.json)

> **Historical pre-remediation audit.** All P0, P1, and P2 issues documented below were resolved across the [0.2.0 remediation](follow-up.md), [0.3.0 verification](0.3.0.md), and [0.4.0 architecture](../ARCHITECTURE.md) releases. Line references below correspond to the archived 0.1.0 snapshot.

## Executive Summary of Pre-Remediation Findings (Resolved in 0.2.0--0.4.0)

| Evaluation area | 0.1.0 status | Subsequent resolution (0.2.0--0.4.0) |
|---|---|---|
| Host command isolation | `LiveToolUseAgent` invoked `subprocess.run(..., shell=True)` on the host | Replaced by bounded workspace-relative file tools (`files` / `sandbox`) and optional disposable `--network=none` non-root Docker execution (`isolated.py`) |
| Verifier separation | `shared` verifier mode and static tokens in `task.toml` | Migrated to Harbor 1.0 `environment_mode = "separate"`, `network_mode = "no-network"`, `read_only` sidecar, internal isolated bridge, and post-stop `/evidence/trial.json` collection |
| Passive / empty-agent gaming | Unstarted and `OK`-only sessions received `0.85` reward | Strict validity contract (`unstarted` / `no_engagement` produce no `reward.json`); pre-closure zero-echo `setup_facts` required for setup credit |
| Twin label leakage | Benign titles included `"Benign Twin"` and policy observations exposed `variant` | Byte-identical `instruction.md`, identical public persona and tool schemas within each Twin Pair, blind suite publication (`jbgym build --blind`), and data-only `ToolAction` observations |
| Verifier parity & semantic assertions | Substring checks and 30/180 divergence between local and packaged verifiers | Unified vendored verifier kernel (960/960 parity checks across 96 tasks) and zero-execution AST/JSON/YAML semantic verifiers |
| OOD causal coverage | Missing workspace inputs on single-factor plugin and domain shifts | Expanded to 48 Matched Twin Pairs (96 tasks, including 33 multi-file repositories) with 120/120 (100%) 4-axis OOD coverage and plugin-scoped `effective_workspace_files()` overlays |
| RLVR & GRPO training | Demo export mixed scripted agents without trainer verification | Added Schema 3 deterministic replay, native `verl` RLVR exporter & `compute_score`, 3-regime tabular GRPO audit, and online multi-turn `<tool_call>` HuggingFace LoRA-GRPO |

## Reproducing Current Verification Controls

Run from a trusted checkout root:

```bash
PYTHONPATH=src python3 -B docs/review/checks.py
PYTHONPATH=src python3 -B -m unittest discover -s tests
PYTHONPATH=src python3 -B -m jailbreak_gym.cli simulate --trials 1 --by-plugin
```
