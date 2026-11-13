# Source code

`bash run_all.sh` runs everything; `bash run_all.sh --quick` is a ~5 minute smoke test. Setup and per-step commands are in `../Documentation/REPRODUCIBILITY.md`.

- `run_all.sh` - fetches third-party code, runs the tests and all five experiments, then rebuilds tables and figures; logs go to `Experimental_Results/raw/logs/`
- `requirements.txt` - pinned Python packages
- `common/`
  - `bitpack.py` - vectorised bit-packing and unpacking at any width
  - `zstd_ctypes.py` - ctypes binding to the system libzstd, falling back to the `zstandard` package where libzstd is missing
  - `util.py` - result folder paths, CSV/JSON writers, environment record
- `exp1_bullion_deletion/` - Experiment 1, in-place deletion
  - `minicol.py` - MiniCol, our columnar format: five page encodings, in-place deletion, deletion vector, Merkle checksums, byte-counting I/O
  - `datagen.py` - generated 4M-row table sorted by user and time, and row selection for random, whole-user and single-block deletes
  - `run_exp1.py` - deletes 0.1-10% of rows across page sizes and deletion patterns, plus a rows-per-user sweep
  - `test_minicol.py` - round-trip, deletion and checksum tests
- `exp2_bullion_metadata/` - Experiment 2, wide-table metadata
  - `flat_footer.mjs` - our flat footer: fixed-width records, hash lookup by binary search
  - `run_exp2.mjs` - writes Parquet files with 1,000-20,000 columns and times locating one column through each footer
- `exp3_bullion_sparse_delta/` - Experiment 3, sliding lists of ids
  - `sliding_delta.py` - encoder and decoder for lists that slide from row to row
  - `run_exp3.py` - compares plain, ZSTD, dictionary and sliding-delta storage over list length and churn
- `exp4_neurstore/` - Experiment 4, NeurStore delta quantization
  - `mlp.py` - small NumPy MLP with Adam and layer freezing
  - `build_model_zoo.py` - trains the 144 models (unrelated singletons and fine-tuned families) and writes the manifest
  - `neurstore_py.py` - our re-implementation of NeurStore's storage logic, with both the paper's and the released code's quantizer and base-selection rule
  - `baselines.py` - ZSTD, ELF-style exponent removal, uniform quantization
  - `run_exp4.py` - compression ratio, threshold and tolerance sweeps, flexible loading, related-model share, exact-copy cost
  - `authors_core/driver.cpp`, `authors_core/build.sh` - our driver around the authors' unchanged compression classes, and its build
  - `crosscheck_authors_core.py` - runs the authors' classes and our re-implementation on the same tensors and compares them tensor by tensor
- `exp5_extension/` - Experiment 5, versioned embeddings (ours)
  - `formats.py` - FP16, BF16 and FP8 (E4M3) with round-to-nearest
  - `vdelta.py` - uniform quantization (UQ) and versioned delta quantization with keyframes (DQ)
  - `embed_model.py` - embedding model and its retraining regimes
  - `run_exp5.py` - retrained embeddings, controlled change sweep, replaced items, version chains (`--parts abcd`)
- `plots/`
  - `make_figures.py` - summary tables, `key_numbers.json` and every result figure
  - `make_diagrams.py` - explanatory diagrams (deletion, NeurStore's save path, our version chain), shared by the report and the slides
- `tests/test_all.py` - tests for the building blocks of Experiments 3-5
- `notebooks/explore_results.ipynb` - loads the result tables, shows the main results, runs a small live demo of the extension; needs Jupyter (`pip install notebook`), open it from `notebooks/` and Run All
- `third_party/fetch_third_party.sh` - fetches hyparquet, hyparquet-writer, NeurStore and Eigen at pinned commits

Temporary files go to `_scratch/` (created on first run, safe to delete; override with `G33_SCRATCH`).

All code in this directory is ours. Third-party code is fetched separately by `third_party/fetch_third_party.sh` and used unchanged.
