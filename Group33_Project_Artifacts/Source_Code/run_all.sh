#!/usr/bin/env bash
# Runs the tests and every experiment, then rebuilds all tables and figures.
#
# Usage: bash run_all.sh [--quick]
# The full run takes about an hour on 2 cores. --quick does a small run of everything in about
# 5 minutes and writes *_quick.csv files, leaving the full results alone.
#
# Needs Python 3 with requirements.txt, Node.js 18+, git and libzstd (or the zstandard package); g++ for the optional
# cross-check against the NeurStore authors' code.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
QUICK="${1:-}"
LOGS=../Experimental_Results/raw/logs
mkdir -p "$LOGS"
SUFFIX=""; [ "$QUICK" = "--quick" ] && SUFFIX="_quick"

echo "== third-party code =="
bash ./third_party/fetch_third_party.sh

echo "== tests =="
python3 exp1_bullion_deletion/test_minicol.py
python3 tests/test_all.py

echo "== exp1: in-place deletion =="
python3 exp1_bullion_deletion/run_exp1.py $QUICK | tee "$LOGS/exp1_run$SUFFIX.log"

echo "== exp2: wide-table metadata =="
node exp2_bullion_metadata/run_exp2.mjs $QUICK | tee "$LOGS/exp2_run$SUFFIX.log"

echo "== exp3: sliding lists =="
python3 exp3_bullion_sparse_delta/run_exp3.py $QUICK | tee "$LOGS/exp3_run$SUFFIX.log"

echo "== exp4: NeurStore =="
# Trains the model collection only if it is not built yet
if [ ! -f ../Datasets/model_zoo_manifest.csv ] || [ -z "$(ls _scratch/model_zoo 2>/dev/null | head -1)" ]; then
  python3 exp4_neurstore/build_model_zoo.py | tee "$LOGS/exp4_build_models.log"
else
  echo "model collection exists; delete _scratch/model_zoo to rebuild"
fi
if [ "$QUICK" != "--quick" ]; then
  # The cross-check against the authors' C++ classes runs only in the full run and needs g++
  if command -v g++ >/dev/null; then
    bash ./exp4_neurstore/authors_core/build.sh
    python3 exp4_neurstore/crosscheck_authors_core.py | tee "$LOGS/exp4_crosscheck.log"
  else
    echo "g++ not found; skipping the cross-check"
  fi
fi
python3 exp4_neurstore/run_exp4.py $QUICK | tee "$LOGS/exp4_run$SUFFIX.log"

echo "== exp5: extension =="
python3 exp5_extension/run_exp5.py $QUICK | tee "$LOGS/exp5_run$SUFFIX.log"

if [ "$QUICK" != "--quick" ]; then
  echo "== tables and figures =="
  python3 plots/make_figures.py
  python3 plots/make_diagrams.py
fi
echo "done"
