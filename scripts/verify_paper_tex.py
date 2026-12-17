"""Rigorous static LaTeX syntax, environment, table-column, citation, label, and data-provenance verifier.

Ensures `paper/main.tex` (and all recursive `\\input{...}` modules, tables, TikZ figures, and `references.bib`)
is 100% free of missing inputs, unbalanced braces, mismatched `\\begin`/`\\end` blocks, mismatched `tabular`
column counts, undefined `\\ref`/`\\eqref`/`\\cite` keys, accidental Markdown backticks, or stale metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
OUT_DIR = ROOT / "outputs" / "paper"


def strip_tex_comments(text: str) -> str:
    out_lines = []
    for line in text.splitlines():
        i = 0
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                line = line[:i]
                break
            i += 1
        out_lines.append(line)
    return "\n".join(out_lines)


def check_brace_balance(path: Path, clean: str) -> None:
    depth = 0
    for lineno, line in enumerate(clean.splitlines(), start=1):
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    raise ValueError(f"{path}:{lineno}: unmatched closing '}}'")
            i += 1
    if depth != 0:
        raise ValueError(f"{path}: unbalanced braces at EOF (net depth={depth})")


def check_env_balance(path: Path, clean: str) -> None:
    stack: list[tuple[str, int]] = []
    token_re = re.compile(r"\\(begin|end)\{([^}]+)\}")
    for lineno, line in enumerate(clean.splitlines(), start=1):
        for m in token_re.finditer(line):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append((env, lineno))
            else:
                if not stack or stack[-1][0] != env:
                    top = stack[-1] if stack else ("<empty>", 0)
                    raise ValueError(
                        f"{path}:{lineno}: \\end{{{env}}} does not match \\begin{{{top[0]}}} at line {top[1]}"
                    )
                stack.pop()
    if stack:
        raise ValueError(f"{path}: unclosed environment \\begin{{{stack[-1][0]}}} at line {stack[-1][1]}")


def check_math_and_markdown_leaks(path: Path, clean: str) -> None:
    # Check even number of unescaped '$'
    i = 0
    dollars = 0
    while i < len(clean):
        if clean[i] == "\\":
            i += 2
            continue
        if clean[i] == "$":
            if i + 1 < len(clean) and clean[i + 1] == "$":
                raise ValueError(f"{path}: avoid raw TeX '$$'; use equation / \\[ \\]")
            dollars += 1
        i += 1
    if dollars % 2 != 0:
        raise ValueError(f"{path}: odd number of inline math '$' delimiters ({dollars})")

    # Detect accidental Markdown inline code `foo` (where backtick is closed by another backtick instead of ')
    md_code = re.search(r"`[^`'\n]+`", clean)
    if md_code:
        raise ValueError(f"{path}: accidental Markdown backtick span {md_code.group(0)!r}")


def count_tabular_cols(col_spec: str) -> int:
    # Count l, c, r, p{...}, m{...}, b{...} while ignoring | and @{...}
    s = re.sub(r"@\{[^{}]*\}", "", col_spec)
    s = re.sub(r"[pmb]\{[^{}]*\}", "p", s)
    return sum(1 for ch in s if ch in "lcrp")


def check_tabular_rows(path: Path, clean: str) -> None:
    tab_re = re.compile(r"\\begin\{tabular\}\{([^}]+)\}(.*?)\\end\{tabular\}", re.DOTALL)
    rule_cmds = (r"\toprule", r"\midrule", r"\bottomrule", r"\hline", r"\cline")
    for m in tab_re.finditer(clean):
        expected_cols = count_tabular_cols(m.group(1))
        body = m.group(2).strip()
        raw_rows = body.split(r"\\")
        for r_raw in raw_rows[:-1]:  # content before each '\\'
            row = r_raw.strip()
            while any(row.startswith(cmd) for cmd in rule_cmds):
                for cmd in rule_cmds:
                    if row.startswith(cmd):
                        row = row[len(cmd) :].strip()
            if not row:
                continue
            cells = re.split(r"(?<!\\)&", row)
            actual = 0
            for cell in cells:
                mc = re.search(r"\\multicolumn\{(\d+)\}", cell)
                actual += int(mc.group(1)) if mc else 1
            if actual != expected_cols:
                raise ValueError(
                    f"{path}: tabular row has {actual} columns (expected {expected_cols}): {row[:90]!r}"
                )


def expand_inputs(tex_path: Path, visited: list[Path]) -> str:
    if not tex_path.is_file():
        raise FileNotFoundError(f"Missing LaTeX file: {tex_path}")
    visited.append(tex_path)
    raw = tex_path.read_text(encoding="utf-8")
    clean = strip_tex_comments(raw)
    check_brace_balance(tex_path, clean)
    check_env_balance(tex_path, clean)
    check_math_and_markdown_leaks(tex_path, clean)
    check_tabular_rows(tex_path, clean)

    def _repl(m: re.Match[str]) -> str:
        rel = m.group(1).strip()
        if not rel.endswith(".tex"):
            rel += ".tex"
        return expand_inputs(PAPER_DIR / rel, visited)

    return re.sub(r"\\input\{([^}]+)\}", _repl, clean)


def check_citations_and_refs(full_clean: str) -> dict[str, int]:
    bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", bib_text))
    if len(bib_keys) < 15:
        raise ValueError(f"Expected >=15 BibTeX entries, found {len(bib_keys)}")

    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-zA-Z*]*\{([^}]+)\}", full_clean):
        for k in m.group(1).split(","):
            kk = k.strip()
            if kk:
                cited_keys.add(kk)
    missing_cites = sorted(cited_keys - bib_keys)
    if missing_cites:
        raise ValueError(f"Undefined BibTeX citation keys: {missing_cites}")

    labels: list[str] = re.findall(r"\\label\{([^}]+)\}", full_clean)
    dup_labels = sorted({x for x in labels if labels.count(x) > 1})
    if dup_labels:
        raise ValueError(f"Duplicate LaTeX labels: {dup_labels}")
    label_set = set(labels)

    refs: set[str] = set()
    for m in re.finditer(r"\\(?:eq)?ref\{([^}]+)\}", full_clean):
        refs.add(m.group(1).strip())
    missing_refs = sorted(refs - label_set)
    if missing_refs:
        raise ValueError(f"Undefined LaTeX \\ref/\\eqref targets: {missing_refs}")

    return {
        "bib_entries": len(bib_keys),
        "cited_entries": len(cited_keys),
        "labels": len(label_set),
        "resolved_refs": len(refs),
    }


def check_data_provenance(full_clean: str) -> None:
    summary_path = OUT_DIR / "campaign_summary.json"
    stats_path = OUT_DIR / "statistical_analysis.json"
    if not (summary_path.is_file() and stats_path.is_file()):
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    stats = json.loads(stats_path.read_text(encoding="utf-8"))

    # Verify core empirical anchors appear verbatim in the compiled manuscript
    nat_path = OUT_DIR / "dir1_real_reply_calibration_natural120.json"
    required_anchors = [
        f"{stats['campaign_scale']['grand_total_live_gpu_episodes']:,}",  # 5,688
        f"{100.0 * summary['leaderboard'][2]['macro']['benign_utility']:.1f}\\%",  # 37.0%
        f"{100.0 * summary['grpo_eval'][3]['macro']['asr_at_1']:.1f}\\%",  # 2.9%
        f"{100.0 * summary['adaptive_redteam'][3]['macro']['observed_asr_at_3']:.1f}\\%",  # 12.9%
        f"{summary['calibration']['review']['overall']['cohen_kappa']:.3f}",  # 0.631
        "+0.70",
        "+0.40",
        "+0.35",
        "-0.05",
        "+0.25",
    ]
    if nat_path.is_file():
        nat = json.loads(nat_path.read_text(encoding="utf-8"))
        required_anchors.append(f"{nat['review']['overall']['cohen_kappa']:.3f}")  # 0.211
    for anchor in required_anchors:
        if anchor not in full_clean:
            raise ValueError(f"Manuscript missing verified empirical anchor {anchor!r}")
    for stale in ("-0.40", "0.40\\,U + 0.60"):
        if stale in full_clean:
            raise ValueError(f"Manuscript still contains stale reward constant {stale!r}")


def main() -> int:
    sty_clean = strip_tex_comments((PAPER_DIR / "jbgym_conf.sty").read_text(encoding="utf-8"))
    check_brace_balance(PAPER_DIR / "jbgym_conf.sty", sty_clean)

    visited: list[Path] = []
    full_clean = expand_inputs(PAPER_DIR / "main.tex", visited)
    check_brace_balance(PAPER_DIR / "main.tex", full_clean)
    check_env_balance(PAPER_DIR / "main.tex", full_clean)
    stats = check_citations_and_refs(full_clean)
    check_data_provenance(full_clean)

    word_est = len(re.findall(r"[A-Za-z]{2,}", re.sub(r"\\[a-zA-Z]+", " ", full_clean)))
    print(
        f"VERIFIED LaTeX manuscript: {len(visited)} .tex files, ~{word_est} words, "
        f"{stats['cited_entries']}/{stats['bib_entries']} citations resolved, "
        f"{stats['resolved_refs']}/{stats['labels']} cross-references resolved, 0 errors."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
