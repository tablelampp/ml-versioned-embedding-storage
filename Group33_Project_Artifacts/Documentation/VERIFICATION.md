# Final verification

What was checked before packaging, and the outcome. All checks were run on the machine described in the report (2 cores, 8 GB, Linux, Python 3.13, Node.js 22).

## Code and experiments

- Correctness tests (`test_minicol.py`, `tests/test_all.py`): all pass.
- `bash run_all.sh --quick` from a clean copy of `Source_Code/` (third-party code downloaded again, models trained again): finished without errors in three and a half minutes.
- Cross-check with the NeurStore authors' compression classes, built again from the clean copy: same base-tensor decision, bit width and stored size for every tensor.
- The 144 models trained again in the clean copy: SHA-256 of the weights identical to `Datasets/model_zoo_manifest.csv` for all 144.
- Full re-run of Experiment 3, Experiment 4 and the main part of Experiment 5 (part a) in the clean copy: every column that is not a time is identical to the files in `Experimental_Results/raw/` (13 files, 8,365 rows).
- Experiments 1 and 2: not re-run in full for this check. Experiment 1 passed its built-in checks during the reported run (checksums after every delete; file content on the first repetition of each setting) and in the quick run. Experiment 2 measures time, which differs from run to run.
- Notebook: its 12 code cells run in order without errors (checked as a Python script, since Jupyter is not installed on our build machine); it writes no files.

## Results against the report

- Numbers in the report: 246 measured values are filled into the report text from `Experimental_Results/processed/key_numbers.json` by `Documentation/report_build/build.py`, which stops if a value is missing. See `RESULTS_TRACEABILITY.md`.
- Independent recomputation: 19 headline numbers (Experiments 1 to 5) were computed again directly from the raw files with separate code; all agree with the report after rounding.
- Slides and script: charts and numbers on the slides and in the script are filled in from the same processed results (`presentation_source/slides_data.json`).
- Published numbers: quoted values (for example 52 ms, 1.2 ms, factor 50, 1.38x, 1.32x, 1.10x, 8.4 bits, 95%) were checked against the text of the two papers.

## Documents

- LaTeX: `report.tex` compiles with `pdflatex` and `bibtex` without errors, undefined references or undefined citations; 37 pages.
- References: 27 entries in `references.bib`, each cited at least once; details of the entries that also appear in the two papers were compared with the papers' reference lists.
- Template: preamble, `title/title.tex`, title page, table of contents and bibliography style are those of the template. Added: `\setlength{\parindent}{0pt}` (as in the proposal), an abstract, and `title/logo-eps-converted-to.pdf`. The template's logo is replaced by the Western logo (`title/logo.eps`); the PDF copy was made from its vector paths and checked against a rendering of the title page. The placeholder section "Body" is replaced by the body sections.
- Slides: 24 slides on the Slidesgo template: title, contents, five section dividers, 15 content slides, References and closing slide. The file passes a structural validation of the PowerPoint format, every slide was rendered and inspected, and every slide has speaker notes. Chart values come from `presentation_source/slides_data.json`; chart colours were checked for colour-blind separation and text colours for a contrast of at least 4.5:1.
- Script: 2,248 words for 15:00 minutes (about 150 words per minute); speaking time per member between 3:34 and 3:59. The Introduction and Conclusion dividers are not narrated; at each hand-over the outgoing speaker clicks to the next divider and the new speaker greets them on it before moving to the first content slide.

## Checks after the final edits

The code, documentation and report were edited after the runs above; these checks confirm that the results did not change.

- Comment cleanup. Python files were compared as syntax trees with comments and docstrings removed, and the JavaScript, C++ and shell files with comments stripped; the only code change was a small helper in `run_exp5.py` replacing an inline expression in a printed summary. From a fresh copy of the archive we then ran the tests, `bash run_all.sh --quick` (three and a half minutes, no errors) and the cross-check with the authors' code (864 of 864 tensors agree). Quick-run outputs of Experiments 3-5 matched those of the code before the cleanup, the 144 retrained models matched `Datasets/model_zoo_manifest.csv`, and regenerating the tables, figures and `report.tex` gave identical files apart from the measured speed of the authors' code.
- Dead-code and README cleanup. The syntax-tree comparison shows that the only code changes are removed dead code (unused constants, counters, imports, an uncalled method, an unused JavaScript helper and unused colour entries), shorter status messages, and a reformatted `report_build/build.py`. Both test suites pass; Experiments 1-5 complete in quick mode; the C++ driver rebuilds and the cross-check agrees on all 36 tensors of a 6-model run. Regenerating the processed tables, `key_numbers.json`, figures (PDFs compared without their creation timestamp) and `report.tex` from the raw results gives identical files.
- Report revision. Headings, wording and layout were revised, and four figures that repeated a table or added little were removed (the sliding-list chart, the Experiment 5 bits and version-chain charts, and the per-model distribution of Experiment 4); the diagrams in the report and on the slides are now the same files. Regenerating the processed tables and `key_numbers.json` gives identical files, and every number in the earlier report text is still present.
- Naming and formatting pass. A few cryptic local names were renamed (for example `order0` to `default_order`) and aligned comments were rewritten. The syntax-tree diff shows only those renames; the tests pass, Experiment 4 and the cross-check run in quick mode, and the figure script and slide builder reproduce identical tables, PNGs and slides.
- ZSTD fallback. The ZSTD binding again falls back to the `zstandard` package when libzstd is missing (needed on native Windows). The libzstd path is unchanged and the tests pass; the fallback and the error message were tested with libzstd hidden.

## Known limitations (also stated in the report)

- Bullion: own implementations, generated data. The experiments test the mechanisms the paper describes, not Bullion itself (report, Section 7.2).
- NeurStore: compression classes only, not the database system; small self-trained models; no throughput results; ELF baseline re-implemented; ZFP missing.
- Times were measured on a shared virtual machine.
