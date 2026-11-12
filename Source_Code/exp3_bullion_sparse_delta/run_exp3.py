"""Experiment 3: storage for long sparse-feature lists that slide over time.

Published claim (Bullion abstract, Section 2.2): Bullion "achieves substantial storage savings
with its optimized encoding scheme for sparse features". The paper gives no number, so this
measures how large the saving is and when it disappears.

Data: a generated clk_seq_cids-style column after Figure 3 of the paper. Each row holds a user's
last L ad ids; from one row to the next a few new ids enter at the head and the oldest drop off.

Usage: python3 run_exp3.py [--quick]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import bitpack, util, zstd_ctypes
import sliding_delta as sd

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--reps", type=int, default=5)
args = ap.parse_args()
TOTAL_IDS = 400_000 if args.quick else 8_000_000  # Ids per data set (rows x list length)
REPS = 2 if args.quick else args.reps
ROWS_PER_USER = 50
ID_SPACE = 5_000_000


# Generates rows sorted by user and time, each user starting from a random list and then adding a
# Poisson(new_per_row) number of new ids per row
def make_column(list_len, new_per_row, seed, rows_per_user=ROWS_PER_USER):
    rng = np.random.default_rng(seed)
    n_rows = max(rows_per_user, TOTAL_IDS // list_len)
    rows = []
    while len(rows) < n_rows:
        cur = rng.integers(1, ID_SPACE, size=list_len, dtype=np.int64)
        rows.append(cur)
        for _ in range(rows_per_user - 1):
            k = min(list_len, int(rng.poisson(new_per_row)))
            if k:
                cur = np.concatenate((rng.integers(1, ID_SPACE, size=k, dtype=np.int64), cur[:list_len - k]))
            rows.append(cur)
    return rows[:n_rows]


# General-purpose compression runs on 1 MiB pages, as in columnar formats
PAGE = 1 << 20


# Returns the total size after compressing buf in independent 1 MiB pages
def zstd_pages(buf, level=3):
    return sum(len(zstd_ctypes.compress(buf[i:i + PAGE], level)) for i in range(0, len(buf), PAGE))


# Returns the bytes each storage method needs for the same rows, plus encoder stats and encode/decode times
def sizes(rows):
    flat = np.concatenate(rows)
    lengths = np.array([r.size for r in rows], dtype=np.uint32)
    plain = flat.astype("<i8").tobytes()
    len_bytes = lengths.tobytes()
    out = {"plain": len(plain) + len(len_bytes)}
    out["plain_zstd"] = zstd_pages(plain) + zstd_pages(len_bytes)
    # Dictionary encoding with bit-packing, what Parquet-style writers usually pick for id columns
    uniq, codes = np.unique(flat, return_inverse=True)
    width = bitpack.bits_needed(max(1, uniq.size - 1))
    packed = bitpack.pack(codes.astype(np.uint64), width)
    dict_bytes = uniq.astype("<i8").tobytes()
    out["dict_bitpack"] = len(packed) + len(dict_bytes) + len(len_bytes)
    out["dict_bitpack_zstd"] = zstd_pages(packed) + zstd_pages(dict_bytes) + zstd_pages(len_bytes)
    t0 = time.perf_counter()
    meta, data, st = sd.encode(rows)
    t_enc = time.perf_counter() - t0
    out["bullion_delta"] = len(meta) + len(data)
    out["bullion_delta_zstd"] = zstd_pages(meta) + zstd_pages(data)
    t0 = time.perf_counter()
    back = sd.decode(meta, data)
    t_dec = time.perf_counter() - t0
    assert len(back) == len(rows) and all(np.array_equal(a, b) for a, b in zip(back, rows)), "round trip failed"
    return out, st, t_enc, t_dec


# Sweeps new ids per row at list length 256, then list length at one new id per row
results = []
SWEEP_NEW = [0, 0.25, 1, 4, 16, 64, 256]
SWEEP_LEN = [16, 64, 256, 1024]
configs = [("new_ids_per_row", 256, n) for n in SWEEP_NEW] + [("list_length", L, 1) for L in SWEEP_LEN if L != 256]
for sweep, L, new in configs:
    for rep in range(REPS):
        rows = make_column(L, new, seed=100 + rep)
        s, st, t_enc, t_dec = sizes(rows)
        for method, nbytes in s.items():
            results.append({"sweep": sweep, "list_length": L, "new_ids_per_row": new, "rep": rep,
                            "rows": len(rows), "method": method, "bytes": nbytes,
                            "bytes_per_row": nbytes / len(rows),
                            "ratio_vs_plain": s["plain"] / nbytes,
                            "delta_rows": st["delta_rows"],
                            "encode_seconds": t_enc if method.startswith("bullion") else "",
                            "decode_seconds": t_dec if method.startswith("bullion") else ""})
    print("L=%4d new/row=%6.2f rows=%6d | plain %.1f MB | zstd %.1fx | dict+zstd %.1fx | delta %.1fx | delta+zstd %.1fx"
          % (L, new, len(rows), s["plain"] / 1e6, s["plain"] / s["plain_zstd"], s["plain"] / s["dict_bitpack_zstd"],
             s["plain"] / s["bullion_delta"], s["plain"] / s["bullion_delta_zstd"]))

suffix = "_quick" if args.quick else ""
util.write_csv(os.path.join(util.RAW, "exp3_sparse_delta_runs%s.csv" % suffix), results)
util.write_json(os.path.join(util.RAW, "exp3_environment%s.json" % suffix),
                dict(util.environment(), total_ids=TOTAL_IDS, reps=REPS, rows_per_user=ROWS_PER_USER,
                     id_space=ID_SPACE, zstd=zstd_ctypes.version(), zstd_level=3, zstd_page_bytes=PAGE))
