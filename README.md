# Database Storage for Machine Learning: Reproducing Bullion and NeurStore, and Extending Them to Versioned Embeddings

COMPSCI 4411/9538, Databases II (Advanced Databases), Group 33, final project.

Christian Rudziak, Connor Cassiotis, Yonas Asmelash, Eyad Sharafeldin

Presentation video(YouTube): https://www.youtube.com/watch?v=-YhlK7FZKCU

Project artifacts for reproducing our work. The report PDF, slides and recording are submitted separately.

## Overview

We reproduced four results from two papers on storage for machine learning, *Bullion: A Column Store for Machine Learning* (Liao et al., CIDR 2025) and *NeurStore: Efficient In-database Deep Learning Model Management System* (Xiang et al., PACMMOD 3(6), 2025), at small scale. Our extension stores each new version of an embedding column as a small, error-bounded difference from the previous version.

## Layout

- `Source_Code/` - experiments 1-5, tests, figure and diagram scripts, a notebook, and `run_all.sh`
- `Datasets/` - the digits data set, the manifest of the 144 models we trained, and how all generated data is produced
- `Experimental_Results/` - `raw/` per-run measurements with logs and environment records, `processed/` summary tables and `key_numbers.json`, `figures/`
- `Final_Report/` - LaTeX source of the report on the course template
- `Documentation/` - reproduction guide, number-to-source traceability, verification record, the proposal, and the generators for the report text and slides

## Results

Published numbers come from the papers, reproduced numbers are our measurements of a published claim, and "ours" means results of the extension or our own analysis.

- Bullion, in-place deletion of 2% of rows. Published: up to 50x less rewritten data. Reproduced: 48.5x for one block of rows with 4 KiB pages, 1.7x for whole users, 1.0x for random rows. The mechanism works, but 50x is only an upper limit.
- Bullion, metadata lookup at 10,000 columns. Published: Parquet 52 ms, Bullion 1.2 ms. Reproduced: Parquet 46.2 ms, our flat footer 0.091 ms. The mechanism works.
- Bullion, encoding for sliding lists. Published: "substantial savings", with no number. Reproduced: 37.5x against plain lists but only 1.14x against plain + ZSTD, so it depends on the baseline.
- NeurStore, compression ratio. Published: 1.38x (ELF 1.32x, ZSTD 1.10x). Reproduced: 1.62x (ELF-style 1.33x, ZSTD 1.08x). Same order; the value depends on how many models are related.
- NeurStore, threshold, tolerance and flexible loading. Published: best threshold 0.1-0.2, no accuracy change below 1e-5, 8.4 bits saved. Reproduced: flat between 0.08 and 0.64, no change up to 1e-5, 9.3 bits saved.
- Our extension, versions of embeddings stored as differences: 7.1 to 10.8 bits per value instead of 16 (FP16) for retrained models, and no gain for a model trained from scratch.

Other findings: in-place deletion leaves deleted values in dictionaries; the formula printed in the NeurStore paper allows twice the promised error, while the released code keeps the bound at the default tolerance; an exact copy of a stored model still costs about 15 bits per weight.

## Scope of the Bullion results

Bullion has no public code or data. Experiments 1 and 3 run our own implementation on generated data, and Experiment 2 compares real Parquet files with a flat footer we designed. They test whether the mechanisms the paper describes produce the claimed effect, and under which conditions; they do not measure Bullion itself or confirm its numbers on production data. Section 7.2 of the report goes through this claim by claim.

## Running it

Details are in `Documentation/REPRODUCIBILITY.md`.

```bash
cd Source_Code
pip install -r requirements.txt  # NumPy, pandas, scikit-learn, matplotlib
bash run_all.sh --quick  # ~5 min: tests, model training, a small run of everything
bash run_all.sh  # ~1 h: full experiments, tables and figures
```

Needs Python 3.10+, Node.js 18+, git and the ZSTD library (libzstd, or `pip install zstandard` where it is missing, e.g. native Windows); g++ only for the optional cross-check against the NeurStore authors' code. No GPU.

To browse the results without re-running anything, open `Source_Code/notebooks/explore_results.ipynb` in Jupyter (`pip install notebook`) and Run All.

## Our code vs. third-party code

- Experiments 1-3 (Bullion): our implementations, written from the paper. Experiment 2 reads and writes real Parquet files with the open-source hyparquet library.
- Experiment 4 (NeurStore): we compile the compression classes of the authors' public code unchanged and drive them from our own program. Reported numbers come from our Python re-implementation, which makes the same decisions as the authors' classes on all 864 tensors. NeurStore did not run as a PostgreSQL extension, and the models are 144 small ones we trained, not the paper's.
- Experiment 5 (extension): entirely ours.
- Third-party code (hyparquet, NeurStore, Eigen) is not included; `Source_Code/third_party/fetch_third_party.sh` fetches it at the commits we used.

## About the commit history

The files within this repository orgiinally belonged to another repository that was first uploadeded to GitHub in one large commit after the project was finished. On December 16, 2026, I deleted the old repository and created a new repository and the commit history was rebuilt so that each commit adds one piece of the project in the order it was made, and the original upload history was replaced.

The commit dates (author and committer) were set during that rebuild, from records of when each piece was made:

- experiment runs: the `timestamp_utc` in `Experimental_Results/raw/exp*_environment.json`
- source files, results and documents: file times in two archives of the project, from November 13 and December 6
- `Final_Report.pdf`, `Presentation_Slides.pdf` and the proposal PDF: the creation date stored in each file

Every commit contains the final version of its files.
