#!/usr/bin/env bash
# Fetches the third-party code the experiments use, pinned to the commits we ran. None of it is
# ours and none of it ships with the project. Needs git and network access.
#
# hyparquet and hyparquet-writer (MIT): Parquet reader and writer for Experiment 2
# neurstore: the authors' code used in Experiment 4
# eigen 3.4.0 (MPL2): header-only maths library required by NeurStore
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# Shallow-fetches one repository at one commit: fetch NAME URL COMMIT
fetch () {
  if [ -d "$1/.git" ] || [ -e "$1/.fetched" ]; then echo "$1 already present"; return; fi
  rm -rf "$1"
  git init -q "$1"
  git -C "$1" remote add origin "$2"
  git -C "$1" fetch -q --depth 1 origin "$3"
  git -C "$1" checkout -q FETCH_HEAD
  touch "$1/.fetched"
  echo "fetched $1 @ $3"
}

fetch hyparquet https://github.com/hyparam/hyparquet 8f4096afaa8da5d0bbd76a0225b44c71ac4fcd83
fetch hyparquet-writer https://github.com/hyparam/hyparquet-writer ea5f25cfcda7c295ed998ff6f01fdc5d870fce05
fetch neurstore https://github.com/neurdb/neurstore 7f16d7516764205a7d7f04f912a4f68661c20b81
fetch eigen https://github.com/eigen-mirror/eigen 3147391d946bb4b6c68edd901f2add6ac1f31f8c

# Points hyparquet-writer's "hyparquet" import at our checkout
mkdir -p hyparquet-writer/node_modules
ln -sfn ../../hyparquet hyparquet-writer/node_modules/hyparquet
echo "third-party code ready"
