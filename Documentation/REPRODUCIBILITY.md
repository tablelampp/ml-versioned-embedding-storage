# Reproducing the experiments

How to run every experiment from a fresh machine and check the results against ours.

## Requirements

Versions in brackets are the ones we used.

- Linux or macOS; on Windows use WSL (Linux 6.18, x86-64)
- Python 3.10 or newer (3.13.18) for Experiments 1, 3, 4, 5 and the figures, with the packages in `Source_Code/requirements.txt` (NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, matplotlib 3.11.2)
- the ZSTD library, `libzstd` (1.5.5), for Experiments 3, 4 and 5 and the notebook demo
- Node.js 18 or newer (22.23.4) for Experiment 2
- git and network access, once, to fetch the third-party code
- optionally g++ with C++17, AVX2 and OpenMP (13.3.0) for the cross-check against the NeurStore authors' code

No GPU. We used a 2-core VM with 8 GB of memory; about 2 GB of free disk is enough.

`libzstd` ships with most Linux systems; otherwise `sudo apt install libzstd1` (or `brew install zstd` on macOS). Where the system library is not available, for example on native Windows, `pip install zstandard` works too: the code falls back to that package. It bundles its own ZSTD version, so compressed sizes can differ slightly from ours; the reported results were measured with libzstd 1.5.5.

## Setup

```bash
cd Group33_Final_Project/Source_Code
python3 -m venv .venv && source .venv/bin/activate  # optional
pip install -r requirements.txt
bash third_party/fetch_third_party.sh
```

`fetch_third_party.sh` fetches the third-party code at the commits we used; none of it is ours or included here:

- hyparquet `8f4096a` (https://github.com/hyparam/hyparquet) - Parquet reader, Experiment 2
- hyparquet-writer `ea5f25c` (https://github.com/hyparam/hyparquet-writer) - Parquet writer, Experiment 2
- NeurStore `7f16d75` (https://github.com/neurdb/neurstore) - the authors' code, Experiment 4 cross-check
- Eigen 3.4.0 `3147391` (https://github.com/eigen-mirror/eigen) - header-only maths library NeurStore needs, Experiment 4 cross-check

## Quick check (~5 minutes)

```bash
bash run_all.sh --quick
```

Runs the tests and a small version of every experiment, writing `*_quick.csv` files to `Experimental_Results/raw/` and leaving the full results alone. The first run also trains the 144 Experiment 4 models. From a clean copy it took three and a half minutes on our machine; ending with `done` means the setup works.

## Full run (~1 hour on 2 cores)

```bash
bash run_all.sh
```

Or step by step from `Source_Code/` (times are from our machine; output paths are under `Experimental_Results/`):

```bash
python3 exp1_bullion_deletion/test_minicol.py && python3 tests/test_all.py  # tests, 1 min
python3 exp1_bullion_deletion/run_exp1.py  # 20 min, raw/exp1_*.csv
node exp2_bullion_metadata/run_exp2.mjs  # 5 min, raw/exp2_*.csv
python3 exp3_bullion_sparse_delta/run_exp3.py  # 3 min, raw/exp3_*.csv
python3 exp4_neurstore/build_model_zoo.py  # 5 min, Datasets/model_zoo_manifest.csv and the models in _scratch/model_zoo/
bash exp4_neurstore/authors_core/build.sh && python3 exp4_neurstore/crosscheck_authors_core.py  # 1 min, raw/exp4_crosscheck_*
python3 exp4_neurstore/run_exp4.py  # 3 min, raw/exp4_*.csv
python3 exp5_extension/run_exp5.py  # 25 min, raw/exp5_*.csv
python3 plots/make_figures.py && python3 plots/make_diagrams.py  # under a minute, processed/ and figures/
```

Experiment 5 can run in parts, e.g. `python3 exp5_extension/run_exp5.py --parts bcd`.

Experiment 2 measures time, so run it on an otherwise idle machine.

Temporary files (test files, the model collection) go to `Source_Code/_scratch/`; set `G33_SCRATCH` to use another folder.

## Results notebook

`Source_Code/notebooks/explore_results.ipynb` loads the processed tables and shows the main result of each experiment, then runs a small live demo of the extension. It does not re-run any experiment.

```bash
pip install notebook  # once, if Jupyter is not installed
cd Source_Code/notebooks && jupyter notebook explore_results.ipynb  # then Run All
```

## Settings

All settings are constants at the top of each run script.

- Experiment 1: 4,000,000 rows, 11 columns, row groups of 1,000,000 rows; page targets of 4 KiB, 64 KiB and 1 MiB; deleted share 0.1% to 10%; random, whole-user and single-block deletes; 5 repetitions; rows-per-user sweep from 10 to 100,000
- Experiment 2: 1,000 to 20,000 columns; 1 or 4 row groups of 128 rows; with and without column statistics; 10 warm-up and 41 timed runs
- Experiment 3: 8,000,000 ids per data set; list length 16 to 1,024; 0 to 256 new ids per row; ZSTD level 3 on 1 MiB pages; 5 data sets per setting
- Experiment 4: 144 models; default tolerance 2^-24 and threshold 0.16; thresholds 0.0025 to 2.56; tolerances 2^-24 to 0.1; 5 random insertion orders
- Experiment 5: 16,173 items x 64 dimensions; 9 versions per chain; 4 retraining regimes; 5 seeds; 2,000 queries for recall@10; 1,024-row pages; ZSTD level 3

## Checking results against ours

- `Experimental_Results/processed/key_numbers.json` holds every number the report quotes; after a full run, `plots/make_figures.py` rewrites it from your results. `Documentation/RESULTS_TRACEABILITY.md` lists where each number is used.
- Byte counts and compression ratios on generated data (Experiments 1, 3 and 5) are fixed by the seeds and should match exactly.
- Results from trained models (Experiment 4, Experiment 5 part a) match exactly on the same software. A different NumPy or BLAS can change the last digits of the weights, so expect small differences (see `Datasets/README.md`).
- Times (Experiment 2, and timings reported as extra information elsewhere) depend on the machine. Expect the same shape (Parquet time grows with the column count, the flat footer stays flat) at different absolute values.

## Built-in checks

The run scripts stop with an error when a check fails.

- Experiment 1 recomputes every checksum from the file after each in-place delete and compares it with the footer, reads the file back and compares it row by row on the first repetition of each setting, and refuses to write a page that grew.
- Experiment 2 reads each Parquet file back with the Parquet reader and compares it with the source values, and requires both footers to return the same position for the column.
- Experiment 3 decodes every encoded column and compares it with the original.
- Experiment 4 reloads and evaluates every model; the cross-check compares our re-implementation with the authors' classes tensor by tensor.
- Experiment 5 checks the error of every decoded version against the tolerance.

## Known limits

- Bullion has no public code, so Experiments 1-3 use our own implementations of the paper's ideas on generated data.
- Experiment 4 runs the compression classes of the NeurStore authors' code, not NeurStore as a PostgreSQL extension, on small models we trained.
- The ELF baseline is our re-implementation of the idea as the NeurStore paper describes it; ZFP is not included.

## NeurStore as a database on real models

We did not do this: our machine could not reach Hugging Face, lacked the PostgreSQL development files needed to compile an extension, and could not run Docker. On a machine with Docker (or PostgreSQL plus its development package, e.g. `postgresql-server-dev-16`) and network access, the authors' repository has a `Dockerfile` and build instructions in its `README.md`:

```bash
git clone https://github.com/neurdb/neurstore && cd neurstore
git checkout 7f16d7516764205a7d7f04f912a4f68661c20b81
# then follow the repository's README
```

Fine-tuned models are on https://huggingface.co; the paper uses DistilBERT fine-tuned on IMDB, Vision Transformer fine-tuned on Beans, and MLPs trained on Avazu. These steps are untested.
