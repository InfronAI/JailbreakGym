.PHONY: pdf clean verify overleaf arxiv

pdf:
	@if command -v pdflatex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode -halt-on-error main.tex && \
		bibtex main && \
		pdflatex -interaction=nonstopmode -halt-on-error main.tex && \
		pdflatex -interaction=nonstopmode -halt-on-error main.tex; \
	elif command -v tectonic >/dev/null 2>&1; then \
		tectonic main.tex; \
	else \
		echo "Error: neither pdflatex nor tectonic found in PATH" >&2; exit 1; \
	fi

verify:
	python3 -B ../scripts/verify_paper_tex.py

overleaf: verify
	mkdir -p ../outputs/paper
	rm -f ../outputs/paper/JailbreakGym_Overleaf_Submission.zip
	zip -r ../outputs/paper/JailbreakGym_Overleaf_Submission.zip \
		main.tex jbgym_conf.sty references.bib Makefile README.md \
		sections/*.tex tables/*.tex figures/*.tex

arxiv: verify
	python3 -B ../scripts/build_arxiv_bundle.py

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.fls *.fdb_latexmk *.synctex.gz *.xdv
