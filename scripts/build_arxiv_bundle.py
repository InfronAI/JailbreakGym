"""Build an arXiv AutoTeX-compliant `.tar.gz` source submission bundle.

Follows official arXiv LaTeX submission rules:
  - Prepends `\\pdfoutput=1` to line 1 of `main.tex` so AutoTeX selects `pdflatex`.
  - Includes compiled `main.bbl` matching `main.tex` basename (required by arXiv; omits raw `.bib`).
  - Excludes compiled `.pdf`, `.aux`, `.log`, `Makefile`, `README.md`, and macOS metadata files.
  - Verifies 100% pure 7-bit ASCII across every `.tex`, `.sty`, and `.bbl` file in the tarball.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
OUT_TAR = ROOT / "outputs" / "paper" / "JailbreakGym_arXiv_Submission.tar.gz"


def _assert_pure_ascii(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    bad = [(i, ch) for i, ch in enumerate(text) if ord(ch) > 127]
    if bad:
        raise ValueError(f"Non-ASCII character(s) found in {path}: {bad[:5]}")


def main() -> int:
    # 1. Verify manuscript integrity first
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "verify_paper_tex.py")],
        cwd=ROOT,
        check=True,
    )

    bbl_path = PAPER_DIR / "main.bbl"
    if not bbl_path.is_file():
        raise FileNotFoundError(
            "Missing paper/main.bbl. Generate it first via `bibtex main` or `tectonic --keep-intermediates main.tex`."
        )
    bbl_text = bbl_path.read_text(encoding="utf-8")
    if r"\begin{thebibliography}" not in bbl_text or r"\end{thebibliography}" not in bbl_text:
        raise ValueError("paper/main.bbl does not contain a valid thebibliography environment")
    _assert_pure_ascii(bbl_path)

    OUT_TAR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="jbg_arxiv_") as tmp:
        stage = Path(tmp)

        # Write arXiv main.tex with literal \pdfoutput=1 on line 1
        main_src = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
        if not main_src.lstrip().startswith(r"\pdfoutput=1"):
            main_src = "\\pdfoutput=1\n" + main_src
        (stage / "main.tex").write_text(main_src, encoding="utf-8")
        _assert_pure_ascii(stage / "main.tex")

        # Copy compiled bibliography and conference style
        shutil.copy2(bbl_path, stage / "main.bbl")
        shutil.copy2(PAPER_DIR / "jbgym_conf.sty", stage / "jbgym_conf.sty")
        _assert_pure_ascii(stage / "jbgym_conf.sty")

        # Copy modular .tex directories (sections, tables, figures)
        for subdir in ("sections", "tables", "figures"):
            dest_dir = stage / subdir
            dest_dir.mkdir(parents=True, exist_ok=True)
            for tex_file in sorted((PAPER_DIR / subdir).glob("*.tex")):
                _assert_pure_ascii(tex_file)
                shutil.copy2(tex_file, dest_dir / tex_file.name)

        # Pack clean deterministic .tar.gz with relative root paths
        members: list[str] = []
        with tarfile.open(OUT_TAR, "w:gz") as tar:
            for item in sorted(stage.rglob("*")):
                if item.is_file():
                    rel = item.relative_to(stage).as_posix()
                    tar.add(item, arcname=rel)
                    members.append(rel)

    print(f"Built arXiv AutoTeX submission tarball: {OUT_TAR} ({OUT_TAR.stat().st_size} bytes, {len(members)} files)")
    for m in members:
        print(f"  - {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
