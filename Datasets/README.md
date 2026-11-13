# Datasets

The experiments use one small public data set plus data and models the scripts generate; nothing needs downloading by hand. The papers' own data is listed at the end, since we could not use it.

## Files here

- `digits.csv.gz` - Optical Recognition of Handwritten Digits (E. Alpaydin, C. Kaynak, 1998): 1,797 images of 8 x 8 pixels, 10 classes, the copy bundled with scikit-learn (`sklearn.datasets.load_digits`). One line per image: 64 pixel values (0-16), then the digit. Source and licence: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits. SHA-256 `09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22`. Used by Experiments 4 and 5; the scripts load it through scikit-learn, so this copy just keeps the data with the project.
- `model_zoo_manifest.csv` - the 144 models of Experiment 4: name, architecture, role (unrelated, family base, fine-tuned variant), parent, learning rate, epochs, weight count, test accuracy and SHA-256 of the weights.

## Generated data

Every generator is seeded, so each run produces the same data.

- Experiment 1, `Source_Code/exp1_bullion_deletion/datagen.py` - 4,000,000 rows x 11 columns sorted by user and time; 81,125 users, about 50 rows each on average (log-normal); seed 33. The rows-per-user sweep uses tables with 10 to 100,000 rows per user, seed 77.
- Experiment 2, `Source_Code/exp2_bullion_metadata/run_exp2.mjs` - Parquet files with 1,000 to 20,000 columns (80% INT64, 10% FLOAT, 5% DOUBLE, 5% strings), 128 rows per row group, 1 or 4 row groups; written to scratch and deleted after timing.
- Experiment 3, `Source_Code/exp3_bullion_sparse_delta/run_exp3.py` - columns of sliding id lists: 8,000,000 ids per data set, list lengths 16 to 1,024, 50 rows per user, ids from 5,000,000 values; seeds 100-104.
- Experiment 5, `Source_Code/exp5_extension/run_exp5.py` - random unit vectors (100,000 items x 64 dimensions) with a controlled change between two versions; seeds 100-104 and 300-304.

## Trained models

`Source_Code/exp4_neurstore/build_model_zoo.py` trains the 144 Experiment 4 models on the digits data into `Source_Code/_scratch/model_zoo/` (about 160 MB; not included since it rebuilds in a few minutes):

- 48 unrelated models, each from different random starting weights
- 6 family bases, each with 15 fine-tuned variants (90 variants)

Architectures: 64-256-128-10, 64-512-256-10 and 64-1024-512-10.

`Source_Code/exp5_extension/embed_model.py` trains a 64-256-64-10 network whose second layer gives the Experiment 5 embeddings, and retrains it to produce versions. Items are the 1,797 digit images plus 8 one-pixel shifts of each (16,173 items).

Training uses NumPy matrix operations, so a different NumPy version or BLAS library can change the last digits of the weights, and with them the manifest hashes and possibly the results slightly. `build_model_zoo.py` writes a fresh manifest on every run, so the hashes can be compared with ours; on the same machine and software, repeated runs give identical models.

## Data used in the papers (not used here)

- Bullion - production advertising data from ByteDance; not public.
- NeurStore - 800 Hugging Face models, 361 GB in total: DistilBERT fine-tuned on IMDB, Vision Transformer fine-tuned on Beans, and MLPs trained on Avazu. The models are public on https://huggingface.co, but the paper does not list the 800 names. Code: https://github.com/neurdb/neurstore.

Our machine could not reach huggingface.co, so we trained our own models. Running Experiment 4 on real models is covered at the end of `Documentation/REPRODUCIBILITY.md`.
