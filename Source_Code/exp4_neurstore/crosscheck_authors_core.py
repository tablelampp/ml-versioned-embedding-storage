"""Runs the NeurStore authors' compression classes and our Python re-implementation on the same
tensors and compares them tensor by tensor.

Needs the driver built by authors_core/build.sh. Writes raw/exp4_crosscheck_tensors.csv (one row
per tensor) and raw/exp4_crosscheck_summary.json.

Usage: python3 crosscheck_authors_core.py [--models 144]
"""
import argparse
import io
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import build_model_zoo as zoo
import neurstore_py as ns
from common import util

ap = argparse.ArgumentParser()
ap.add_argument("--models", type=int, default=144)
args = ap.parse_args()
DRIVER = os.path.join(os.path.dirname(__file__), "authors_core", "ns_core_driver")
if not os.path.exists(DRIVER):
    sys.exit("driver not built: run authors_core/build.sh first")

models = zoo.ordered_models(seed=0)[: args.models]
work = os.path.join(util.SCRATCH, "exp4")
os.makedirs(work, exist_ok=True)
# Writes every tensor to one binary file for the driver: "G33T", model count, then per model the
# tensor count and each tensor as (size, float32 values)
blob = os.path.join(work, "tensors.bin")
with open(blob, "wb") as f:
    f.write(b"G33T" + np.uint32(len(models)).tobytes())
    for m in models:
        params = zoo.load(m["model_id"])
        f.write(np.uint32(len(params)).tobytes())
        for t in params:
            f.write(np.uint64(t.size).tobytes() + np.ascontiguousarray(t, dtype="<f4").tobytes())

summary = {"models": len(models), "neurstore_commit": "7f16d7516764205a7d7f04f912a4f68661c20b81"}
rows = []
for tol, tol_name in ((2.0 ** -24, "2^-24"), (1e-5, "1e-5"), (1e-3, "1e-3")):
    # Runs the authors' classes: per-tensor CSV on stdout, JSON totals on the last stderr line
    proc = subprocess.run([DRIVER, blob, repr(tol), "paper", "0.16"], capture_output=True, text=True, check=True)
    a = pd.read_csv(io.StringIO(proc.stdout))
    stats = json.loads(proc.stderr.strip().splitlines()[-1])
    # Runs our re-implementation on the same tensors and measures the reconstruction error in float64
    store = ns.NeurStorePy(tolerance=tol, tau=0.16, rule="paper", quantizer="code")
    ours = []
    for mi, m in enumerate(models):
        params = zoo.load(m["model_id"])
        recs = store.save_model(m["model_id"], params)
        back = store.load_model(m["model_id"])
        for ti, (r, t, b) in enumerate(zip(recs, params, back)):
            base = store.bases[r["dim"]][r["base_id"]]
            x = t.reshape(-1).astype(np.float64)
            rebuilt = ns.dequantize(base["q"], base["scale"], base["zp"]) + (r["q"].astype(np.float64) - r["zp"]) * r["scale"]
            ours.append({"model": mi, "tensor": ti, "dim": r["dim"], "new_base": int(r["new_base"]),
                         "delta_range": r["delta_range"], "nbit": r["nbit"],
                         # The driver passes a flat shape, so its header has one dimension
                         "packet_bytes": r["delta_bytes"] - 4 * (len(t.shape) - 1),
                         "max_abs_err": float(np.abs(rebuilt - x).max())})
    # Joins both sides on (model, tensor) and counts where they agree
    o = pd.DataFrame(ours)
    j = a.merge(o, on=["model", "tensor", "dim"], suffixes=("_authors", "_ours"))
    assert len(j) == len(a) == len(o)
    j.insert(0, "tolerance", tol_name)
    rows.append(j)
    summary[tol_name] = {
        "tensors": int(len(j)),
        "same_new_base_decision": int((j.new_base_authors == j.new_base_ours).sum()),
        "same_bit_width": int((j.nbit_authors == j.nbit_ours).sum()),
        "same_packet_bytes": int((j.packet_bytes_authors == j.packet_bytes_ours).sum()),
        "max_relative_difference_in_delta_range": float(
            (np.abs(j.delta_range_authors - j.delta_range_ours) / np.maximum(j.delta_range_ours, 1e-300)).max()),
        "authors_total_packet_bytes": int(j.packet_bytes_authors.sum()),
        "ours_total_packet_bytes": int(j.packet_bytes_ours.sum()),
        "authors_base_tensors": stats["base_tensors"], "ours_base_tensors": store.n_bases(),
        "authors_max_error_over_tolerance": float((j.max_abs_err_authors / tol).max()),
        "ours_max_error_over_tolerance": float((j.max_abs_err_ours / tol).max()),
        "authors_compress_seconds": stats["compress_seconds"],
        "authors_throughput_MB_per_s": stats["raw_bytes"] / 1e6 / stats["compress_seconds"],
        "raw_bytes": stats["raw_bytes"],
        "authors_ratio_packets_plus_base_payload": stats["raw_bytes"] / (stats["packet_bytes"] + stats["base_payload_bytes"]),
    }
    s = summary[tol_name]
    print("tolerance %-6s: %d tensors | same base decision %d | same bit width %d | same bytes %d | "
          "bases authors/ours %d/%d | max err/p authors %.3f ours %.3f | %.0f MB/s"
          % (tol_name, s["tensors"], s["same_new_base_decision"], s["same_bit_width"], s["same_packet_bytes"],
             s["authors_base_tensors"], s["ours_base_tensors"], s["authors_max_error_over_tolerance"],
             s["ours_max_error_over_tolerance"], s["authors_throughput_MB_per_s"]))

pd.concat(rows).to_csv(os.path.join(util.RAW, "exp4_crosscheck_tensors.csv"), index=False)
util.write_json(os.path.join(util.RAW, "exp4_crosscheck_summary.json"), dict(summary, environment=util.environment()))
os.remove(blob)
