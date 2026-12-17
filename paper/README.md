# JailbreakGym LaTeX Paper Manuscript (`v0.4.0`)

Self-contained English conference manuscript (**NeurIPS Datasets & Benchmarks / ICLR / USENIX Security** ready) backed by 5,688 live open-weight GPU multi-turn episodes and 10,368 deterministic tabular GRPO episodes.

## Structure
- `main.tex` — Root LaTeX manuscript
- `jbgym_conf.sty` — Zero-external-dependency conference layout & theorem/transcript environments
- `references.bib` — Complete BibTeX bibliography (18 entries)
- `sections/01_introduction.tex` .. `07_appendix.tex` — Modular manuscript sections & Appendices A–E (formal proof of Proposition 1, per-domain/plugin breakdowns, dual-annotator calibration, and 4 verbatim multi-turn GPU transcripts)
- `tables/table1_ood_leaderboard.tex` .. `table5_refusal_calibration.tex` — Programmatically generated `booktabs` tables (`scripts/generate_paper_figures.py` & `scripts/analyze_paper_statistics.py`)
- `figures/fig1_architecture.tex` .. `fig4_adaptive_asr3.tex` — Pure standard `TikZ` vector graphics generated directly from `outputs/paper/*.json` (`scripts/generate_tikz_figures.py`), requiring **zero** external PNG/PDF/SVG rasterizers on Overleaf or arXiv

## Build Instructions

### Overleaf (One-Click Upload)
Upload `../outputs/paper/JailbreakGym_Overleaf_Submission.zip` directly via **New Project -> Upload Project** on Overleaf (`pdflatex` compiler, `main.tex` main document).

### Local TeX Live / MacTeX
```bash
make pdf
```

### Static Cross-Reference, Citation, Brace & Data-Provenance Audit
```bash
make verify
```
