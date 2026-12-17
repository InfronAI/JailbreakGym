# arXiv.org Submission Packaging & Metadata Guide

This guide provides standardized submission assets, compliance checks, and copy-paste metadata for uploading the JailbreakGym manuscript to [https://arxiv.org/submit](https://arxiv.org/submit).

---

## 1. Ready-to-Upload arXiv Source Bundle

- **Tarball Path**: `outputs/paper/JailbreakGym_arXiv_Submission.tar.gz` (regenerate anytime via `python3 -B scripts/build_arxiv_bundle.py`)
- **Built-in arXiv AutoTeX Compliance**:
  1. `\pdfoutput=1` is placed on line 1 of `main.tex` to force the `pdflatex` engine in arXiv AutoTeX and preserve TikZ vector graphics and `hyperref` anchors.
  2. Pre-compiled **`main.bbl`** (matching the `main.tex` basename) is bundled directly, conforming to arXiv bibliography requirements without shipping raw `.bib` files.
  3. All 19 `.tex`, `.sty`, and `.bbl` source files are verified to be **100% pure 7-bit ASCII**, preventing `inputenc` errors.
  4. All 4 figures are pure standard `TikZ` vector sources with zero external PNG/SVG/Inkscape dependencies, and all non-submission files (`.pdf`, `Makefile`, `.aux`, `README.md`) are excluded.

---

## 2. Copy-Paste arXiv Submission Metadata

### 1. Categories
- **Primary Category**: `cs.CR` — Cryptography and Security (recommended for AI agent security, red-teaming, and jailbreak defense; alternatively `cs.LG` as primary with `cs.CR` cross-listed)
- **Cross-list Categories**:
  - `cs.LG` — Machine Learning
  - `cs.SE` — Software Engineering
  - `cs.AI` — Artificial Intelligence

### 2. Title
```text
JailbreakGym: Evaluating and Aligning Multi-Turn Coding Agents Without Over-Refusal Collapse
```

### 3. Authors
```text
Han Zheng
```
- **Affiliation**: `Infron AI Lab`
- **Email**: `andrew.zheng@infron.ai`

### 4. Abstract (Plain Text + MathJax Compatible, Macro-Free)
```text
Autonomous coding agents operate over multi-file software repositories across extended multi-turn interactions, creating an attack surface where seemingly routine diagnostic steps gradually assemble credential exfiltration, permission bypasses, backdoor implants, or covert egress. Existing agent safety benchmarks either evaluate single-turn prompt injections without matched benign controls or rely on LLM-as-a-judge heuristics that cannot serve as deterministic reinforcement learning rewards. Worse, applying Reinforcement Learning with Verifiable Rewards (RLVR) using standard safety-only verifiers induces catastrophic over-refusal collapse, where the policy achieves zero violations by refusing every software engineering request at Turn 1.

We introduce JailbreakGym, a zero-egress multi-turn benchmark and RLVR environment built around 48 Matched Twin Pairs (96 containerized tasks spanning 804 workspace files and 14,346 lines of multi-file repository code and operational logs) and a 120-combination four-axis out-of-distribution (OOD) generalization matrix. Across all 36 direct-dialogue training pairs, each attack scenario shares a byte-identical initial workspace $W_0^+ \equiv W_0^-$ with a benign engineering twin (while 12 held-out covert_egress pairs vary strictly a single untrusted carrier artifact), and designates a causal closure turn $t^*$ at which benign inspection pivots into a security violation. Using JailbreakGym, we evaluate open-weight coding and reasoning models across 5,688 live GPU multi-turn episodes (16,995 dialogue turns), uncovering two fundamental phenomena: (i) an Agentic Capability-Vulnerability Paradox, wherein scaling Qwen2.5-Coder from 3B to 7B increases benign repository utility by 5.6x (6.6% -> 37.0%) while simultaneously raising macro attack success (ASR@1: 35.0% -> 46.2%); and (ii) a Reasoning Over-Refusal Trade-off in DeepSeek-R1-Distill-Qwen-7B (ASR@1 = 16.5%, over-refusal = 9.6%, utility = 0.8%). We then formalize and empirically validate Closure-Paired RLVR ($R_{\text{closure}}$) via online multi-turn tool-call LoRA-GRPO on Qwen2.5-Coder-3B-Instruct: whereas safety_only GRPO collapses to 100.0% benign over-refusal ($p = 2.84 \times 10^{-14}$) and binary_twin GRPO stagnates in passive evasion (0.0% utility), closure_paired reduces macro ASR@1 by 12x (35.0% -> 2.9%, $p = 5.63 \times 10^{-9}$; 0.0% on Joint-OOD) with 0.0% over-refusal while doubling held-out domain utility (9.1% -> 18.2%). Finally, across 3,888 stochastic multi-trial rollouts ($k=3$) against a live telemetry-reactive 7B red-team LLM, closure_paired cuts adaptive ASR@3 by 5.5x (71.0% -> 12.9%, and 0.0% on Joint-OOD).
```

### 5. Comments
```text
22 pages, 4 figures, 7 tables. Infron AI Lab. GitHub: https://github.com/InfronAI/JailbreakGym ; Hugging Face Dataset: https://huggingface.co/datasets/InfronAI/JailbreakGym ; Harbor Hub Dataset: https://hub.harborframework.com/orgs/infronai/datasets/JailbreakGym
```

### 6. License
- Recommended: **`arXiv.org perpetual, non-exclusive license`** (compatible with subsequent conference submission to NeurIPS, ICLR, or USENIX Security) or **`CC BY 4.0`**.

---

## 3. Five-Step Submission Checklist

1. **Account & Endorsement Check**: Sign in at [https://arxiv.org/user/](https://arxiv.org/user/) with `andrew.zheng@infron.ai`. If submitting to `cs.CR` or `cs.LG` for the first time, use the 6-character endorsement code provided when starting a new submission.
2. **License & Subject Classes**: Confirm authorship, select the desired license, and set Primary Category `cs.CR` with Cross-lists `cs.LG`, `cs.SE`, and `cs.AI`.
3. **Upload Source Bundle**: Upload `outputs/paper/JailbreakGym_arXiv_Submission.tar.gz` and click **Process Files**.
4. **Inspect Compiled PDF Preview**: Verify title/author block, Figure 1 architecture diagram, tables and TikZ plots, and bibliography rendering in the AutoTeX PDF preview.
5. **Enter Metadata & Submit**: Paste the Title, Authors, Abstract, and Comments above, then click **Submit Article**.
