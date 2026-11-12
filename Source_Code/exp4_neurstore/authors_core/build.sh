#!/usr/bin/env bash
# Builds ns_core_driver from driver.cpp and the NeurStore authors' compression sources.
# Requires ../../third_party/fetch_third_party.sh to have run. Needs g++ with C++17, AVX2 and OpenMP.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
TP=../../third_party
NS=$TP/neurstore
# Fails early if the third-party checkouts are missing
for d in "$NS/include" "$NS/external/hnswlib" "$TP/eigen/Eigen"; do
  [ -d "$d" ] || { echo "missing $d - run third_party/fetch_third_party.sh first"; exit 1; }
done
g++ -std=c++17 -O3 -mavx2 -mfma -fopenmp -w \
  -I"$NS/include" -I"$NS/external/hnswlib" -I"$TP/eigen" \
  driver.cpp \
  "$NS/src/neurstore/compress/method/delta_quant_compress.cpp" \
  "$NS/src/neurstore/compress/utils/bit_utils.cpp" \
  "$NS/src/neurstore/compress/index/quantized_hnsw_hnswlib.cpp" \
  "$NS/src/neurstore/compress/strategy/strategy.cpp" \
  "$NS/src/neurstore/compress/strategy/standard_nbits_strategy.cpp" \
  "$NS/src/neurstore/compress/strategy/distance_strategy.cpp" \
  "$NS/src/neurstore/utils/tensor.cpp" \
  "$NS/src/neurstore/utils/timer.cpp" \
  -o ns_core_driver
echo "built $(pwd)/ns_core_driver"
