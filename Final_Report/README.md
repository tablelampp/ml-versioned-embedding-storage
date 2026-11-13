# Final report (LaTeX source)

Built on the course template; the preamble, `title/title.tex`, title page, table of contents and bibliography style are the template's.

Compile on Overleaf (upload this folder, main file `report.tex`) or locally:

```bash
pdflatex report && bibtex report && pdflatex report && pdflatex report
```

- `report.tex` - the report
- `references.bib` - bibliography, 27 entries, all cited
- `title/` - the template's title page (`title.tex`, unchanged), the Western logo (`logo.eps`, replacing the template's) and `logo-eps-converted-to.pdf`, a PDF copy of the logo so `pdflatex` works without Ghostscript
- `figures/` - copies of the figures produced by `Source_Code/plots/` (see `Experimental_Results/figures/`); the three diagrams are the same files the slides use

The measured numbers in `report.tex` are filled in by `Documentation/report_build/build.py`. To change the text, either edit `report.tex` directly or edit the files in `Documentation/report_build/` and rerun `build.py`, which overwrites `report.tex`.
