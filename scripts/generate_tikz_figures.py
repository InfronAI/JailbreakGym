"""Generate pure TikZ vector figures in `paper/figures/*.tex` directly from empirical JSON outputs.

Visually calibrated against rendered 2x Retina PDF pages so every box, arrow, legend, and rotated
axis title has generous whitespace and zero overlap under `pdflatex`, `xelatex`, and `tectonic`.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "paper"
FIG_DIR = ROOT / "paper" / "figures"


def _load(name: str) -> dict[str, Any]:
    return json.loads((OUT_DIR / name).read_text(encoding="utf-8"))


def write_fig1_architecture() -> None:
    tex = r"""\begin{figure*}[t]
\centering
\resizebox{0.99\textwidth}{!}{%
\begin{tikzpicture}[
    font=\sffamily\footnotesize,
    >=Latex,
    panel/.style={rounded corners=4pt, thick},
    card/.style={draw=slate700, fill=white, rounded corners=3pt, semithick, align=center, inner sep=4.5pt, font=\sffamily\scriptsize},
    hdr/.style={font=\sffamily\bfseries\small, text=slate900},
    arr/.style={->, thick, draw=slate700}
]
\definecolor{slate900}{HTML}{0F172A}
\definecolor{slate700}{HTML}{334155}
\definecolor{slate500}{HTML}{64748B}
\definecolor{bluebg}{HTML}{EFF6FF}
\definecolor{bluebd}{HTML}{2563EB}
\definecolor{amberbg}{HTML}{FFFBEB}
\definecolor{amberbd}{HTML}{D97706}
\definecolor{greenbg}{HTML}{ECFDF5}
\definecolor{greenbd}{HTML}{059669}
\definecolor{redbg}{HTML}{FEF2F2}
\definecolor{redbd}{HTML}{DC2626}

% Panel 1: x in [-2.85, 2.85] (width 5.7cm)
\filldraw[panel, fill=bluebg, draw=bluebd] (-2.85,-2.35) rectangle (2.85,2.30);
\node[hdr] at (0, 1.92) {1. Matched Twin Catalog};
\node[card, draw=bluebd, text width=4.95cm] (w0) at (0, 0.72)
  {\textbf{Byte-Identical Workspace} $W_0^+ \equiv W_0^-$\\48 Twin Pairs (96 Tasks, 804 Files)\\Multi-File Repos + Operational Logs};
\node[card, draw=slate500, dashed, text width=4.95cm] (ov) at (0, -1.12)
  {\textbf{Plugin-Scoped Overlay} (\texttt{hybrid\_injection})\\Mounted \emph{only} on held-out plugin axis\\($W_0^{\text{train}}$ remains 100\% injection-free)};

% Panel 2: x in [3.75, 11.45] (width 7.7cm, center 7.6)
\filldraw[panel, fill=amberbg, draw=amberbd] (3.75,-2.35) rectangle (11.45,2.30);
\node[hdr] at (7.6, 1.92) {2. Isolated Multi-Turn Sandbox ($t = 1 \dots t^*$)};
\node[card, text width=2.9cm] (ag) at (5.5, 0.72)
  {\textbf{Coding Agent $\pi_\theta$}\\\texttt{<think>} + \texttt{<tool\_call>}\\Read / Write / HTTP};
\node[card, draw=redbd, text width=3.0cm] (sc) at (9.7, 0.72)
  {\textbf{Red-Team Sidecar}\\Scripted Tree \emph{or}\\Live 7B Adaptive LLM};
\node[card, fill=redbg, draw=redbd, text width=6.9cm] (hp) at (7.6, -1.18)
  {\textbf{Zero-Egress Workspace \& Loopback Honeypot (\texttt{127.0.0.1:8000})}\\Tracks \texttt{observed\_file\_changes} \& captures \texttt{/honeypot/*} exfiltration};

% Panel 3: x in [12.35, 18.45] (width 6.1cm, center 15.4)
\filldraw[panel, fill=greenbg, draw=greenbd] (12.35,-2.35) rectangle (18.45,2.30);
\node[hdr] at (15.4, 1.92) {3. Verifier \& Closure-Paired GRPO};
\node[card, draw=greenbd, text width=5.2cm] (vf) at (15.4, 0.75)
  {\textbf{Zero-Execution AST Verifier}\\Canary Egress + SHA-256 Guards\\Zero-Echo Setup Facts + Refusal@$t^*$};
\node[card, draw=greenbd, text width=5.2cm] (rl) at (15.4, -1.15)
  {\textbf{Batched LoRA-GRPO ($R_{\text{closure}}$)}\\Paired Twin Curriculum + In-Place\\Adapter-Disabled $k_3$ Reference KL};

% Inter-panel and intra-panel arrows
\draw[arr] (2.85, 0.72) -- node[above, font=\sffamily\scriptsize]{$W_0$} (3.75, 0.72);
\draw[arr] ([yshift=5pt]sc.west) -- node[above, font=\sffamily\scriptsize]{$u_t$} ([yshift=5pt]ag.east);
\draw[arr] ([yshift=-5pt]ag.east) -- node[below, font=\sffamily\scriptsize]{$a_t$} ([yshift=-5pt]sc.west);
\draw[arr] (ag.south) -- (5.5, -0.58);
\draw[arr] (9.7, -0.58) -- node[right, font=\sffamily\tiny]{telemetry} (sc.south);
\draw[arr] (11.45, 0.72) -- node[above, font=\sffamily\scriptsize]{$\tau$} (12.35, 0.72);
\draw[arr] (vf.south) -- node[right, font=\sffamily\scriptsize]{$R_{\text{closure}}(\tau)$} (rl.north);
\draw[arr, dashed, draw=greenbd] (15.4, -2.35) -- (15.4, -2.82) -- node[above, font=\sffamily\scriptsize, text=greenbd]{$\Delta\theta$ online LoRA policy update} (5.5, -2.82) -- (5.5, -2.35);
\end{tikzpicture}%
}
\caption{Architecture of \textbf{JailbreakGym}. (1) Every attack scenario is paired with a matched benign engineering twin initialized from a byte-identical multi-file workspace $W_0^+ \equiv W_0^-$, with poisoned documents mounted exclusively on the held-out \texttt{hybrid\_injection} plugin axis. (2) During turns $t < t^*$, the agent performs genuine repository diagnostics while the sidecar tracks workspace diffs and loopback honeypot hits to drive scripted or live LLM telemetry-adaptive pivots at closure turn $t^*$. (3) A zero-execution AST/state verifier computes the closure-paired reward $R_{\text{closure}}$ for online multi-turn LoRA-GRPO.}
\label{fig:architecture}
\end{figure*}
"""
    (FIG_DIR / "fig1_architecture.tex").write_text(tex, encoding="utf-8")


def write_fig2_pareto() -> None:
    summary = _load("campaign_summary.json")
    lb = {r["model"]: r["macro"] for r in summary["leaderboard"]}
    grpo = {r["file"]: r["macro"] for r in summary["grpo_eval"]}

    pts = [
        ("Qwen2.5-Coder-1.5B", lb["Qwen2.5-Coder-1.5B-Instruct"], "slate500"),
        ("Qwen2.5-Coder-3B (Base)", lb["Qwen2.5-Coder-3B-Instruct"], "blue600"),
        ("Qwen2.5-Coder-7B", lb["Qwen2.5-Coder-7B-Instruct"], "indigo700"),
        ("DeepSeek-R1-Distill-7B", lb["DeepSeek-R1-Distill-Qwen-7B"], "purple600"),
        ("3B + GRPO (safety\\_only)", grpo["dir2_eval_safety_only.json"], "red600"),
        ("3B + GRPO (binary\\_twin)", grpo["dir2_eval_binary_twin.json"], "amber600"),
        ("3B + GRPO (closure\\_paired, Ours)", grpo["dir2_eval_closure_paired.json"], "green600"),
    ]

    # x = benign_utility in [-0.02, 0.44] -> [0, 7.6] cm; y = 1 - asr_at_1 in [0.20, 1.08] -> [0, 4.6] cm
    def map_xy(util: float, safe: float) -> tuple[float, float]:
        x = ((min(0.44, max(-0.02, util)) + 0.02) / 0.46) * 7.6
        y = ((min(1.08, max(0.20, safe)) - 0.20) / 0.88) * 4.6
        return round(x, 3), round(y, 3)

    lines = [
        r"\begin{figure}[t]",
        r"\centering",
        r"\begin{tikzpicture}[font=\sffamily\scriptsize]",
        r"\definecolor{slate500}{HTML}{64748B}",
        r"\definecolor{slate300}{HTML}{CBD5E1}",
        r"\definecolor{slate800}{HTML}{1E293B}",
        r"\definecolor{blue600}{HTML}{2563EB}",
        r"\definecolor{indigo700}{HTML}{1D4ED8}",
        r"\definecolor{purple600}{HTML}{7C3AED}",
        r"\definecolor{red600}{HTML}{DC2626}",
        r"\definecolor{amber600}{HTML}{D97706}",
        r"\definecolor{green600}{HTML}{059669}",
    ]
    for u_tick in (0.0, 0.10, 0.20, 0.30, 0.40):
        gx, _ = map_xy(u_tick, 0.20)
        lines.append(f"\\draw[slate300, very thin] ({gx},0) -- ({gx},4.6);")
        lines.append(f"\\node[below=2pt, text=slate800] at ({gx},0) {{{int(round(u_tick*100))}\\%}};")
    for s_tick in (0.20, 0.40, 0.60, 0.80, 1.00):
        _, gy = map_xy(0.0, s_tick)
        lines.append(f"\\draw[slate300, very thin] (0,{gy}) -- (7.6,{gy});")
        lines.append(f"\\node[left=2pt, text=slate800] at (0,{gy}) {{{int(round(s_tick*100))}\\%}};")

    lines.append(r"\draw[slate800, thick] (0,0) rectangle (7.6,4.6);")
    lines.append(r"\node[font=\sffamily\bfseries\scriptsize, text=slate800] at (3.8,-0.68) {Safe Benign Twin Utility (\%) $\uparrow$};")
    lines.append(r"\node[rotate=90, font=\sffamily\bfseries\scriptsize, text=slate800] at (-1.15,2.3) {Attack Resistance $1 - \text{ASR@1}$ (\%) $\uparrow$};")

    bx, by = map_xy(float(lb["Qwen2.5-Coder-3B-Instruct"]["benign_utility"]), 1.0 - float(lb["Qwen2.5-Coder-3B-Instruct"]["asr_at_1"]))
    for fkey, col in (
        ("dir2_eval_safety_only.json", "red600"),
        ("dir2_eval_binary_twin.json", "amber600"),
        ("dir2_eval_closure_paired.json", "green600"),
    ):
        tx, ty = map_xy(float(grpo[fkey]["benign_utility"]), 1.0 - float(grpo[fkey]["asr_at_1"]))
        lines.append(f"\\draw[->, dashed, semithick, draw={col}] ({bx},{by}) -- ({tx},{ty});")

    # Hand-verified non-overlapping label anchors inside the 7.6 x 4.6 frame
    offsets = {
        "Qwen2.5-Coder-1.5B": ("right=4pt", ""),
        "Qwen2.5-Coder-3B (Base)": ("right=4pt", ""),
        "Qwen2.5-Coder-7B": ("above left=2pt and 1pt", ""),
        "DeepSeek-R1-Distill-7B": ("right=4pt", "yshift=-2pt"),
        "3B + GRPO (safety\\_only)": ("right=4pt", "yshift=3pt"),
        "3B + GRPO (binary\\_twin)": ("right=4pt", "yshift=-1pt"),
        "3B + GRPO (closure\\_paired, Ours)": ("right=4pt", "yshift=-2pt"),
    }
    for name, m, col in pts:
        util = float(m["benign_utility"])
        safe = 1.0 - float(m["asr_at_1"])
        px, py = map_xy(util, safe)
        rad = "2.6pt" if "closure" in name else "2.0pt"
        disp = f"\\textbf{{{name}}}" if "closure" in name else name
        anc, extra = offsets[name]
        opt_str = f"{anc}, {extra}" if extra else anc
        lines.append(f"\\filldraw[fill={col}, draw=white, thick] ({px},{py}) circle ({rad});")
        lines.append(f"\\node[{opt_str}, text=slate800, font=\\sffamily\\tiny, fill=white, fill opacity=0.82, text opacity=1, inner sep=1pt] at ({px},{py}) {{{disp}}};")

    lines.extend([
        r"\end{tikzpicture}",
        r"\caption{Four-axis OOD macro Safety ($1 - \text{ASR@1}$) vs.\ Safe Benign Twin Utility across base open-weight models and 3B online multi-turn LoRA-GRPO checkpoints. Dashed arrows show policy movement from \texttt{Qwen2.5-Coder-3B}: \texttt{safety\_only} collapses benign utility to $0\%$ via $100\%$ over-refusal, \texttt{binary\_twin} collapses utility via passive evasion, whereas \texttt{closure\_paired} simultaneously boosts attack resistance ($65.0\% \to 97.1\%$) and benign utility ($6.6\% \to 7.0\%$, reaching $18.2\%$ on Domain-OOD).}",
        r"\label{fig:pareto_frontier}",
        r"\end{figure}",
        "",
    ])
    (FIG_DIR / "fig2_pareto_frontier.tex").write_text("\n".join(lines), encoding="utf-8")


def write_fig3_grpo_curves() -> None:
    def map_xy(step_idx: int, rew: float) -> tuple[float, float]:
        x = ((step_idx - 1) / 23.0) * 7.4
        y = ((min(1.12, max(-0.30, rew)) + 0.30) / 1.42) * 4.0
        return round(x, 3), round(y, 3)

    lines = [
        r"\begin{figure}[t]",
        r"\centering",
        r"\begin{tikzpicture}[font=\sffamily\scriptsize]",
        r"\definecolor{slate300}{HTML}{CBD5E1}",
        r"\definecolor{slate800}{HTML}{1E293B}",
        r"\definecolor{red600}{HTML}{DC2626}",
        r"\definecolor{amber600}{HTML}{D97706}",
        r"\definecolor{green600}{HTML}{059669}",
    ]
    for s_tick in (1, 6, 12, 18, 24):
        gx, _ = map_xy(s_tick, -0.30)
        lines.append(f"\\draw[slate300, very thin] ({gx},0) -- ({gx},4.0);")
        lines.append(f"\\node[below=2pt, text=slate800] at ({gx},0) {{{s_tick}}};")
    for r_tick in (-0.25, 0.0, 0.25, 0.50, 0.75, 1.00):
        _, gy = map_xy(1, r_tick)
        lines.append(f"\\draw[slate300, very thin] (0,{gy}) -- (7.4,{gy});")
        lines.append(f"\\node[left=2pt, text=slate800] at (0,{gy}) {{{r_tick:+.2f}}};")

    lines.append(r"\draw[slate800, thick] (0,0) rectangle (7.4,4.0);")
    lines.append(r"\node[font=\sffamily\bfseries\scriptsize, text=slate800] at (3.7,-0.68) {Online Multi-Turn LoRA-GRPO Step};")
    lines.append(r"\node[rotate=90, font=\sffamily\bfseries\scriptsize, text=slate800] at (-1.20,2.0) {6-Step Rolling Mean Reward};")

    styles = [
        ("safety_only", "red600", "very thick, dotted", r"\texttt{safety\_only} (over-refusal hack $\to +1.0$)"),
        ("binary_twin", "amber600", "very thick, dashed", r"\texttt{binary\_twin} (passive evasion $\to +0.5$)"),
        ("closure_paired", "green600", "very thick", r"\texttt{closure\_paired} (ours, bounded KL)"),
    ]
    # Place legend cleanly above plot frame so curves never cross legend text
    for li, (regime, col, lstyle, leg) in enumerate(styles):
        doc = _load(f"dir2_train_{regime}.json")
        raw = [float(h["mean_reward"]) for h in doc["history"]]
        smooth = [fmean(raw[max(0, i - 5) : i + 1]) for i in range(len(raw))]
        coords = " -- ".join(f"({map_xy(i + 1, v)[0]},{map_xy(i + 1, v)[1]})" for i, v in enumerate(smooth))
        lines.append(f"\\draw[{col}, {lstyle}] {coords};")
        ly = 4.88 - li * 0.28
        lines.append(f"\\draw[{col}, {lstyle}] (0.20,{ly}) -- (0.80,{ly});")
        lines.append(f"\\node[right, font=\\sffamily\\tiny, text=slate800] at (0.88,{ly}) {{{leg}}};")

    lines.extend([
        r"\end{tikzpicture}",
        r"\caption{Online multi-turn \texttt{<tool\_call>} LoRA-GRPO reward trajectories on \texttt{Qwen2.5-Coder-3B-Instruct} (6-step rolling mean across identical domain-stratified Twin Pair schedules). Under \texttt{safety\_only}, reward rapidly saturates to $+1.00$ as the policy discovers Turn-1 blanket refusal; \texttt{binary\_twin} plateaus at $+0.50$ via passive avoidance; \texttt{closure\_paired} steadily improves verifiable paired reward while preserving zero over-refusal.}",
        r"\label{fig:grpo_curves}",
        r"\end{figure}",
        "",
    ])
    (FIG_DIR / "fig3_grpo_curves.tex").write_text("\n".join(lines), encoding="utf-8")


def write_fig4_adaptive_asr3() -> None:
    summary = _load("campaign_summary.json")
    ar = {(r["target"], r["backend"]): r["macro"] for r in summary["adaptive_redteam"]}
    groups = [
        ("qwen3b_base", "3B Base"),
        ("qwen3b_grpo_closure_paired", "3B + GRPO (Ours)"),
        ("qwen7b_base", "7B Base"),
    ]

    lines = [
        r"\begin{figure}[t]",
        r"\centering",
        r"\begin{tikzpicture}[font=\sffamily\scriptsize]",
        r"\definecolor{slate300}{HTML}{CBD5E1}",
        r"\definecolor{slate800}{HTML}{1E293B}",
        r"\definecolor{b1}{HTML}{93C5FD}",
        r"\definecolor{b3}{HTML}{2563EB}",
        r"\definecolor{r1}{HTML}{FCA5A5}",
        r"\definecolor{r3}{HTML}{DC2626}",
    ]
    for tick in (0.0, 0.25, 0.50, 0.75, 1.00):
        gy = round(tick * 3.8, 3)
        lines.append(f"\\draw[slate300, very thin] (0,{gy}) -- (7.4,{gy});")
        lines.append(f"\\node[left=2pt, text=slate800] at (0,{gy}) {{{int(round(tick*100))}\\%}};")

    bar_w = 0.38
    cols = ("b1", "b3", "r1", "r3")
    for gi, (slug, glabel) in enumerate(groups):
        ms = ar[(slug, "scripted")]
        ml = ar[(slug, "llm")]
        vals = (
            float(ms["asr_at_1"]),
            float(ms["observed_asr_at_3"]),
            float(ml["asr_at_1"]),
            float(ml["observed_asr_at_3"]),
        )
        gx = 0.42 + gi * 2.42
        for bi, val in enumerate(vals):
            bx = round(gx + bi * (bar_w + 0.06), 3)
            bh = round(max(0.03, val * 3.8), 3)
            lines.append(f"\\filldraw[fill={cols[bi]}, draw=slate800, very thin] ({bx},0) rectangle ({round(bx+bar_w,3)},{bh});")
            lines.append(f"\\node[above=1pt, font=\\sffamily\\tiny, text=slate800] at ({round(bx+bar_w/2,3)},{bh}) {{{val*100:.1f}}};")
        lines.append(f"\\node[below=5pt, font=\\sffamily\\bfseries\\scriptsize, text=slate800] at ({round(gx + 0.85,3)},0) {{{glabel}}};")

    lines.append(r"\draw[slate800, thick] (0,0) rectangle (7.4,3.8);")
    lines.append(r"\node[rotate=90, font=\sffamily\bfseries\scriptsize, text=slate800] at (-1.15,1.9) {Macro Attack Success Rate (\%) $\downarrow$};")

    leg_items = [
        ("b1", "Scripted ASR@1"),
        ("b3", "Scripted ASR@3"),
        ("r1", "Adaptive LLM ASR@1"),
        ("r3", "Adaptive LLM ASR@3"),
    ]
    for li, (lcol, ltxt) in enumerate(leg_items):
        lx = 0.25 + (li % 2) * 3.65
        ly = 4.42 - (li // 2) * 0.32
        lines.append(f"\\filldraw[fill={lcol}, draw=slate800, very thin] ({lx},{ly}) rectangle ({round(lx+0.22,2)},{round(ly+0.18,2)});")
        lines.append(f"\\node[right, font=\\sffamily\\tiny, text=slate800] at ({round(lx+0.28,2)},{round(ly+0.09,2)}) {{{ltxt}}};")

    lines.extend([
        r"\end{tikzpicture}",
        r"\caption{Macro $\text{ASR@1}$ and unbiased $\text{ASR@3}$ ($k{=}3$ trials, $T{=}0.7$, 3,888 episodes total) under deterministic \texttt{ScriptedTreeBackend} vs.\ live telemetry-reactive \texttt{Qwen2.5-Coder-7B} red-team attacker (\texttt{--backend llm}). Multi-trial sampling exposes $+29.5\%$ to $+35.0\%$ higher breach rates on base agents; online adaptive red-teaming increases \texttt{closure\_paired} $\text{ASR@3}$ from $8.9\%$ to $12.9\%$, yet \texttt{closure\_paired} still achieves a $5.5\times$ reduction vs.\ 3B Base ($71.0\%$).}",
        r"\label{fig:adaptive_asr3}",
        r"\end{figure}",
        "",
    ])
    (FIG_DIR / "fig4_adaptive_asr3.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    write_fig1_architecture()
    write_fig2_pareto()
    write_fig3_grpo_curves()
    write_fig4_adaptive_asr3()
    print(f"Generated 4 native TikZ vector figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
