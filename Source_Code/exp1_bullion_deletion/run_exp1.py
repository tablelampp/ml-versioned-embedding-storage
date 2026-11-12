"""Experiment 1: I/O saved by Bullion-style in-place deletion.

Published claim (Bullion, Section 2.1): "When deleting 2% of rows within a file, data rewrite
I/O costs can decrease by up to a factor of 50."

Measures, with real file I/O on MiniCol, the bytes rewritten to delete rows in place against a
full rewrite, varying the deleted fraction, the page size and how deleted rows are spread.

Usage: python3 run_exp1.py [--rows 4000000] [--reps 5] [--quick]
"""
import argparse
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import minicol as mc
from datagen import make_table, pick_rows
from common import util

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=4_000_000)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--quick", action="store_true", help="small smoke-test run")
args = ap.parse_args()

N = 100_000 if args.quick else args.rows
REPS = 2 if args.quick else args.reps
PAGE_BYTES = [4 * 1024, 64 * 1024, 1024 * 1024]
FRACTIONS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]
PATTERNS = ["scattered", "by_user", "one_range"]
ROWS_PER_GROUP = 25_000 if args.quick else 1_000_000
USER_SWEEP = [10, 100, 1000, 10_000, 100_000]  # Mean rows per user in the second sweep

work = os.path.join(util.SCRATCH, "exp1")
os.makedirs(work, exist_ok=True)
table, schema, counts = make_table(N, seed=33)
print("table: %d rows, %d users, %d columns" % (N, counts.size, len(schema)))

# Writes one base file per page size, then deletes every (fraction, pattern) from a fresh copy of it
runs, layouts = [], []
for pb in PAGE_BYTES:
    base = os.path.join(work, "base_%d.minicol" % pb)
    t0 = time.perf_counter()
    file_bytes = mc.write_table(base, table, schema, target_page_bytes=pb, rows_per_group=ROWS_PER_GROUP)
    t_write = time.perf_counter() - t0
    _, _, _, meta, arrays = mc.read_table(base)
    data_bytes = int(arrays["page_slot"].sum())
    n_col = len(meta["columns"])
    # Records rows per page, page count and bytes of every column
    for ci, c in enumerate(meta["columns"]):
        pages = [pg for rg in range(meta["n_row_groups"])
                 for pg in range(arrays["chunk_page_start"][rg * n_col + ci], arrays["chunk_page_start"][rg * n_col + ci + 1])]
        layouts.append({"page_target_bytes": pb, "column": c["name"], "encoding": c["enc"],
                        "rows_per_page": c["rows_per_page"], "pages": len(pages),
                        "column_bytes": int(arrays["page_slot"][pages].sum())})
    print("page target %7d B: file %.2f MB, data %.2f MB, %d pages, write %.2fs"
          % (pb, file_bytes / 1e6, data_bytes / 1e6, arrays["page_off"].size, t_write))

    for frac in FRACTIONS:
        for pattern in PATTERNS:
            for rep in range(REPS):
                rng = np.random.default_rng(1000 * rep + int(frac * 1e6) + len(pattern))
                rows = pick_rows(N, counts, frac, pattern, rng)
                path = os.path.join(work, "run.minicol")
                shutil.copyfile(base, path)

                t0 = time.perf_counter()
                st = mc.delete_in_place(path, rows, sync=True)
                t_inplace = time.perf_counter() - t0

                # Checks the checksums on every run and the full file content on the first repetition
                keep = np.ones(N, dtype=bool)
                keep[rows] = False
                ok, hashed_full = mc.verify_checksums(path)
                assert ok
                if rep == 0:
                    got, deleted, _, _, _ = mc.read_table(path)
                    assert np.array_equal(deleted, ~keep)
                    for k in table:
                        assert np.array_equal(got[k], table[k][keep]), k
                # Counts dictionary values that only deleted rows used; they stay verbatim in the footer dictionary
                live_codes = np.unique(table["user_handle"][keep])
                dead_codes = np.setdiff1d(np.unique(table["user_handle"][rows]), live_codes)
                orphan_handles = int(dead_codes.size)

                # Times the baseline once per setting: read everything, write a new file without the deleted rows
                t_full = float("nan")
                full_written = float("nan")
                if rep == 0:
                    t0 = time.perf_counter()
                    full_table, _, _, _, _ = mc.read_table(base)
                    new_table = {k: v[keep] for k, v in full_table.items()}
                    out = os.path.join(work, "rewrite.minicol")
                    full_written = mc.write_table(out, new_table, schema, target_page_bytes=pb,
                                                  rows_per_group=ROWS_PER_GROUP)
                    with open(out, "rb") as fh:
                        os.fsync(fh.fileno())
                    t_full = time.perf_counter() - t0
                    os.remove(out)

                # Estimates the share of data bytes touched if deleted rows were independent of each other
                expect = sum(l["column_bytes"] * (1 - (1 - frac) ** l["rows_per_page"])
                             for l in layouts if l["page_target_bytes"] == pb) / data_bytes
                runs.append({
                    "page_target_bytes": pb, "fraction": frac, "pattern": pattern, "rep": rep,
                    "rows_deleted": st["rows_deleted"], "actual_fraction": st["rows_deleted"] / N,
                    "pages_touched": st["pages_touched"], "pages_total": st["pages_total"],
                    "data_bytes_total": st["data_bytes_total"], "file_bytes": st["file_bytes"],
                    "inplace_data_bytes_written": st["data_bytes_written"],
                    "inplace_footer_bytes_written": st["footer_bytes_written"],
                    "inplace_bytes_written": st["bytes_written"],
                    "inplace_bytes_read": st["bytes_read"],
                    "full_rewrite_bytes_written": full_written,
                    "full_rewrite_bytes_read": st["file_bytes"],
                    "data_reduction_factor": st["data_bytes_total"] / max(1, st["data_bytes_written"]),
                    "total_reduction_factor": st["file_bytes"] / st["bytes_written"],
                    "independent_model_data_share": expect,
                    "bytes_hashed_incremental": st["bytes_hashed_incremental"],
                    "bytes_hashed_full": hashed_full,
                    "orphan_dictionary_entries": orphan_handles,
                    "seconds_inplace": t_inplace, "seconds_full_rewrite": t_full,
                })
                os.remove(path)
            last = runs[-1]
            print("  f=%5.3f %-9s pages %5d/%5d  data reduction %7.1fx  total %6.1fx"
                  % (frac, pattern, last["pages_touched"], last["pages_total"],
                     last["data_reduction_factor"], last["total_reduction_factor"]))
    os.remove(base)

suffix = "_quick" if args.quick else ""
util.write_csv(os.path.join(util.RAW, "exp1_deletion_runs%s.csv" % suffix), runs)

# Deletes 2% of rows as whole users while varying rows per user, to find when user-level
# deletes are clustered enough for in-place deletion to pay off
sweep = []
FRAC = 0.02
for rows_per_user in USER_SWEEP:
    if rows_per_user * 20 > N:
        continue
    tbl, sch, cnt = make_table(N, seed=77, mean_rows_per_user=float(rows_per_user))
    for pb in PAGE_BYTES:
        base = os.path.join(work, "sweep_base.minicol")
        mc.write_table(base, tbl, sch, target_page_bytes=pb, rows_per_group=ROWS_PER_GROUP)
        for rep in range(REPS):
            rng = np.random.default_rng(500 + rep)
            rows = pick_rows(N, cnt, FRAC, "by_user", rng)
            path = os.path.join(work, "run.minicol")
            shutil.copyfile(base, path)
            st = mc.delete_in_place(path, rows, sync=True)
            ok, _ = mc.verify_checksums(path)
            assert ok
            sweep.append({
                "mean_rows_per_user": rows_per_user, "users": int(cnt.size), "page_target_bytes": pb,
                "fraction": FRAC, "rep": rep, "rows_deleted": st["rows_deleted"],
                "actual_fraction": st["rows_deleted"] / N,
                "pages_touched": st["pages_touched"], "pages_total": st["pages_total"],
                "data_bytes_total": st["data_bytes_total"],
                "inplace_data_bytes_written": st["data_bytes_written"],
                "inplace_bytes_written": st["bytes_written"], "file_bytes": st["file_bytes"],
                "data_reduction_factor": st["data_bytes_total"] / max(1, st["data_bytes_written"]),
                "total_reduction_factor": st["file_bytes"] / st["bytes_written"],
            })
            os.remove(path)
        os.remove(base)
        print("rows/user %6d page %7d: data reduction %.1fx (deleted %.2f%%)"
              % (rows_per_user, pb, sweep[-1]["data_reduction_factor"], 100 * sweep[-1]["actual_fraction"]))
util.write_csv(os.path.join(util.RAW, "exp1_rows_per_user_sweep%s.csv" % suffix), sweep)
util.write_csv(os.path.join(util.RAW, "exp1_page_layout%s.csv" % suffix), layouts)
util.write_json(os.path.join(util.RAW, "exp1_environment%s.json" % suffix),
                dict(util.environment(), rows=N, reps=REPS, rows_per_group=ROWS_PER_GROUP, users=int(counts.size)))
