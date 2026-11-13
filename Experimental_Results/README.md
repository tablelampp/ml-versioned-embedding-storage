# Experimental results

Everything here was written by the scripts in `Source_Code/`; nothing was edited by hand. Sizes are in bytes and times in seconds unless the column name says `ms`.

## raw/

One row per measurement. Paths below are relative to `Source_Code/`.

- `exp1_deletion_runs.csv` (`exp1_bullion_deletion/run_exp1.py`) - one row per in-place delete: page size, deleted share, pattern, repetition, pages touched, bytes read and written, reduction factors, times
- `exp1_page_layout.csv` (same) - rows per page and bytes of every column at each page size
- `exp1_rows_per_user_sweep.csv` (same) - whole-user deletes of 2% of rows in tables with 10 to 100,000 rows per user
- `exp2_metadata_runs.csv` (`exp2_bullion_metadata/run_exp2.mjs`) - one row per timed lookup: format (parquet or flat), columns, row groups, statistics on/off, footer size, read/parse/lookup/total ms
- `exp3_sparse_delta_runs.csv` (`exp3_bullion_sparse_delta/run_exp3.py`) - one row per data set and storage method: bytes, bytes per row, ratio against plain storage
- `exp4_storage_scaling.csv`, `exp4_per_model.csv`, `exp4_related_share.csv`, `exp4_duplicate_model.csv` (`exp4_neurstore/run_exp4.py`) - compression ratios of all methods as the collection grows, per model, by share of related models, and for an exact copy
- `exp4_tau_sweep.csv`, `exp4_tolerance_sweep.csv`, `exp4_flexible_loading.csv`, `exp4_flexible_bits.csv` (same) - similarity-threshold sweep; tolerance sweep with every model's accuracy; flexible loading per model and per tensor
- `exp4_error_bound.csv`, `exp4_rule_comparison.csv` (same) - largest error over the tolerance for the paper's floor formula, the paper with rounding, and the released code; the paper's threshold rule against the code's random rule
- `exp4_crosscheck_tensors.csv`, `exp4_crosscheck_summary.json` (`exp4_neurstore/crosscheck_authors_core.py`) - tensor-by-tensor comparison of the authors' compression classes with our re-implementation
- `exp5_retrained_embeddings.csv`, `exp5_drift_of_regimes.csv` (`exp5_extension/run_exp5.py`, part a) - bits per value, errors and recall@10 for every stored version, method, seed and error-matching rule; how much the embeddings changed per regime
- `exp5_change_sweep.csv`, `exp5_replaced_items.csv`, `exp5_version_chains.csv` (same, parts b-d) - controlled change between two versions; replaced items; 17-version chains with keyframes at different intervals
- `exp*_environment.json` - machine, software versions and settings of each run
- `logs/` - console output of the full runs. Experiment 5 ran in parts (`--parts`), so it has three logs: part a, parts b-d, and part d again after a column was added to its output.

## processed/

Summary tables from `Source_Code/plots/make_figures.py`: medians (and minimum, maximum or quartiles where named) over the repetitions in `raw/`. `key_numbers.json` holds every value the report and slides quote; `Documentation/RESULTS_TRACEABILITY.md` maps each one to where it is used.

## figures/

Every figure in the report, as PDF and PNG.

- `fig_exp*` - result figures drawn from the processed tables by `make_figures.py`
- `fig_diagram_*` - explanatory diagrams from `make_diagrams.py`, in the slide template's colours; the PDFs are used in the report and the PNGs on the slides; no measurements
