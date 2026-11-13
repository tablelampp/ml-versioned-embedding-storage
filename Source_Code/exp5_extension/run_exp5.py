"""Experiment 5 (our extension): versions of an embedding column stored as error-bounded deltas.

Hypothesis (Goal 3 of the proposal): after retraining, storing new embeddings as small
differences from the previous version needs fewer bytes than FP16, BF16 or FP8 at the same
accuracy and search quality (recall@10).

Part a tries two ways of choosing the tolerance p. "same max error" sets p to the fixed format's
maximum error. "same RMS error" sets p = sqrt(3) x the fixed format's RMS error, which gives the
same RMS error and a smaller maximum error; it is the stricter comparison, and parts b, c and d
use it.

Usage: python3 run_exp5.py [--quick] [--parts abcd]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import embed_model as em
import formats as F
import vdelta as vd
from common import bitpack, util, zstd_ctypes

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--parts", default="abcd", help="which parts to run: a = retrained embeddings, b = change sweep, "
                "c = replaced items, d = version chains (default: all)")
args = ap.parse_args()
suffix = "_quick" if args.quick else ""
PAGE_ROWS = 1024
N_VERSIONS = 4 if args.quick else 9
SEEDS = [0] if args.quick else [0, 1, 2, 3, 4]
N_QUERIES = 500 if args.quick else 2000
K = 10


# Returns bits per value after compressing the array's bytes with ZSTD in 1 MiB pages
def zstd_bits(arr):
    raw = arr.tobytes()
    page = 1 << 20
    return 8.0 * sum(len(zstd_ctypes.compress(raw[i:i + page], 3)) for i in range(0, len(raw), page)) / arr.size


# Returns the k nearest items by inner product for each query, excluding the query item itself
def topk(db, queries, qidx, k=K):
    s = queries @ db.T
    s[np.arange(len(qidx)), qidx] = -np.inf
    # Copies the slice so the full index array is not kept alive
    return np.argpartition(-s, k, axis=1)[:, :k].copy()


# Returns the median of one field over the rows of one method
def median_of(rows, method, key="bits_per_value"):
    return float(np.median([r[key] for r in rows if r["method"] == method]))


# Returns recall@10 of searching the decoded embeddings against the true neighbours
def recall(truth, db, queries, qidx):
    got = topk(db.astype(np.float32), queries, qidx)
    return float(np.mean([len(set(a) & set(b)) / K for a, b in zip(truth, got)]))


# Returns (maximum absolute error, RMS error) of y against x
def err(y, x):
    d = np.asarray(y, dtype=np.float64) - x
    return float(np.abs(d).max()), float(np.sqrt((d * d).mean()))


# Returns the tolerance that matches the fixed format's RMS error on every version. Uniform rounding
# with tolerance p has RMS error p / sqrt(3), so p = sqrt(3) x RMS, which is always below the format's
# maximum error.
def strict_tolerance(name, versions):
    enc, dec, _ = F.FIXED[name]
    stats = [err(dec(enc(v)), v) for v in versions]
    p = min(s[1] for s in stats) * np.sqrt(3.0)
    assert p <= min(s[0] for s in stats)
    return p


# Part a: compares fixed formats, UQ and DQ on embeddings from a retrained model
rows, drift_rows = [], []
t_start = time.time()
for regime in (em.REGIMES if "a" in args.parts else ()):
    for seed in SEEDS:
        versions = em.make_versions(regime, N_VERSIONS, seed=seed)
        n_items, dim = versions[0].shape
        rng = np.random.default_rng(seed)
        qidx = rng.choice(n_items, size=N_QUERIES, replace=False)
        # Encodes every version with each fixed format: decoded values, max error, RMS error, bits with ZSTD
        fixed = {}
        for name, (enc, dec, bits) in F.FIXED.items():
            fixed[name] = []
            for v in versions:
                code = enc(v)
                y = dec(code)
                fixed[name].append((y,) + err(y, v) + (zstd_bits(code),))
        for t in range(1, N_VERSIONS):
            d = versions[t].astype(np.float64) - versions[t - 1]
            drift_rows.append({"regime": regime, "seed": seed, "version": t,
                               "relative_change": float(np.linalg.norm(d) / np.linalg.norm(versions[t - 1])),
                               "max_abs_change": float(np.abs(d).max()),
                               "value_range": float(versions[t].max() - versions[t].min())})
        truths = [topk(v, v[qidx], qidx) for v in versions]
        for name, (enc, dec, bits) in F.FIXED.items():
            # Runs UQ and DQ at both tolerances: the looser one matches only the maximum error, the
            # stricter one matches the RMS error and gives a smaller maximum error
            p_max = min(f[1] for f in fixed[name])
            p_rms = strict_tolerance(name, versions)
            for matching, p in (("same max error", p_max), ("same RMS error", p_rms)):
                chain = vd.VersionedColumn(p, keyframe_interval=None, page_rows=PAGE_ROWS)
                for t, v in enumerate(versions):
                    chain.append(v)
                    if t == 0:
                        continue
                    x = v.astype(np.float64)
                    q = v[qidx]
                    y_f, emax_f, rmse_f, zb = fixed[name][t]
                    uq = vd.uq_encode(x, p, PAGE_ROWS)
                    y_uq = vd.uq_decode(uq, p, x.shape)
                    y_dq, _ = chain.read(t)
                    assert err(y_dq, x)[0] <= p * (1 + 1e-9)
                    common = {"regime": regime, "seed": seed, "version": t, "target": name, "matching": matching,
                              "tolerance": p, "items": n_items, "dim": dim}
                    if matching == "same max error":
                        rows.append(dict(common, method=name, bits_per_value=bits, max_error=emax_f, rmse=rmse_f,
                                         recall_at_10=recall(truths[t], y_f, q, qidx)))
                        rows.append(dict(common, method=name + " + ZSTD", bits_per_value=zb, max_error=emax_f,
                                         rmse=rmse_f, recall_at_10=rows[-1]["recall_at_10"]))
                    for label, pages, y in (("UQ", uq, y_uq), ("DQ (ours)", chain.versions[t][1], y_dq)):
                        e = err(y, x)
                        r = recall(truths[t], y, q, qidx)
                        rows.append(dict(common, method=label, bits_per_value=8.0 * vd.pages_bytes(pages) / x.size,
                                         max_error=e[0], rmse=e[1], recall_at_10=r))
                        rows.append(dict(common, method=label + " + ZSTD",
                                         bits_per_value=8.0 * vd.pages_bytes(pages, True) / x.size,
                                         max_error=e[0], rmse=e[1], recall_at_10=r))
    last = [r for r in rows if r["regime"] == regime and r["target"] == "FP16" and r["matching"] == "same RMS error"]
    fx = [r for r in rows if r["regime"] == regime and r["method"] in ("FP16", "FP16 + ZSTD")]
    dr = float(np.median([r["relative_change"] for r in drift_rows if r["regime"] == regime]))
    print("%-8s change %.4f | FP16 16 bits (%.2f with ZSTD), recall %.4f | same RMS error: UQ+ZSTD %.2f | DQ %.2f | "
          "DQ+ZSTD %.2f bits, recall %.4f  [%.0fs]"
          % (regime, dr, median_of(fx, "FP16 + ZSTD"), median_of(fx, "FP16", "recall_at_10"), median_of(last, "UQ + ZSTD"),
             median_of(last, "DQ (ours)"), median_of(last, "DQ (ours) + ZSTD"), median_of(last, "DQ (ours)", "recall_at_10"),
             time.time() - t_start))
if "a" in args.parts:
    util.write_csv(os.path.join(util.RAW, "exp5_retrained_embeddings%s.csv" % suffix), rows)
    util.write_csv(os.path.join(util.RAW, "exp5_drift_of_regimes%s.csv" % suffix), drift_rows)

# Part b: sweeps how much random unit vectors change between two versions
N, D = (20_000, 64) if args.quick else (100_000, 64)
sweep = []
SWEEP = [0.01, 1.0] if args.quick else [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
for rel in (SWEEP if "b" in args.parts else ()):
    for seed in SEEDS:
        rng = np.random.default_rng(100 + seed)
        v0 = rng.standard_normal((N, D)).astype(np.float32)
        v0 /= np.linalg.norm(v0, axis=1, keepdims=True)
        noise = rng.standard_normal((N, D)).astype(np.float32)
        # Scales the noise so the expected relative change is rel
        v1 = v0 + rel * noise / np.sqrt(D)
        v1 /= np.linalg.norm(v1, axis=1, keepdims=True)
        actual = float(np.linalg.norm(v1.astype(np.float64) - v0) / np.linalg.norm(v0))
        for name, (enc, dec, bits) in F.FIXED.items():
            code = enc(v1)
            p = strict_tolerance(name, [v0, v1])
            chain = vd.VersionedColumn(p, keyframe_interval=None, page_rows=PAGE_ROWS)
            chain.append(v0)
            chain.append(v1)
            uq = vd.uq_encode(v1.astype(np.float64), p, PAGE_ROWS)
            sweep.append({"relative_change_target": rel, "relative_change": actual, "seed": seed, "target": name,
                          "tolerance": p, "bits_fixed": bits, "bits_fixed_zstd": zstd_bits(code),
                          "bits_uq": 8.0 * vd.pages_bytes(uq) / v1.size,
                          "bits_uq_zstd": 8.0 * vd.pages_bytes(uq, True) / v1.size,
                          "bits_dq": 8.0 * chain.version_bytes(1) / v1.size,
                          "bits_dq_zstd": 8.0 * chain.version_bytes(1, True) / v1.size})
    s = [r for r in sweep if r["relative_change_target"] == rel and r["target"] == "FP16"]
    print("change %.3f vs FP16: UQ %.2f | DQ %.2f | DQ+ZSTD %.2f bits per value"
          % (rel, np.median([r["bits_uq"] for r in s]), np.median([r["bits_dq"] for r in s]),
             np.median([r["bits_dq_zstd"] for r in s])))
if "b" in args.parts:
    util.write_csv(os.path.join(util.RAW, "exp5_change_sweep%s.csv" % suffix), sweep)

# Part c: replaces a fraction of items completely (new or re-embedded items), spread out or together
out_rows = []
FRACS = [0.0, 0.01] if args.quick else [0.0, 0.001, 0.01, 0.1]
for frac in (FRACS if "c" in args.parts else ()):
    for layout in ("spread", "together"):
        for page_rows in (64, 1024, N):
            for seed in SEEDS:
                rng = np.random.default_rng(300 + seed)
                v0 = rng.standard_normal((N, D)).astype(np.float32)
                v0 /= np.linalg.norm(v0, axis=1, keepdims=True)
                v1 = v0 + 0.01 * rng.standard_normal((N, D)).astype(np.float32) / np.sqrt(D)
                n_out = int(round(frac * N))
                if n_out:
                    idx = rng.choice(N, size=n_out, replace=False) if layout == "spread" else np.arange(N - n_out, N)
                    v1[idx] = rng.standard_normal((n_out, D)).astype(np.float32)
                v1 /= np.linalg.norm(v1, axis=1, keepdims=True)
                p = strict_tolerance("FP16", [v0, v1])
                chain = vd.VersionedColumn(p, keyframe_interval=None, page_rows=page_rows)
                chain.append(v0)
                chain.append(v1)
                out_rows.append({"changed_fraction": frac, "layout": layout, "page_rows": page_rows, "seed": seed,
                                 "tolerance": p, "bits_dq": 8.0 * chain.version_bytes(1) / v1.size,
                                 "bits_dq_zstd": 8.0 * chain.version_bytes(1, True) / v1.size})
    s = [r for r in out_rows if r["changed_fraction"] == frac and r["page_rows"] == 1024]
    print("items replaced %.3f: DQ %.2f bits (spread) / %.2f (together); with ZSTD %.2f / %.2f"
          % (frac, np.median([r["bits_dq"] for r in s if r["layout"] == "spread"]),
             np.median([r["bits_dq"] for r in s if r["layout"] == "together"]),
             np.median([r["bits_dq_zstd"] for r in s if r["layout"] == "spread"]),
             np.median([r["bits_dq_zstd"] for r in s if r["layout"] == "together"])))
if "c" in args.parts:
    util.write_csv(os.path.join(util.RAW, "exp5_replaced_items%s.csv" % suffix), out_rows)

# Part d: stores chains of versions with different keyframe intervals; measures storage, bytes read and decode time
chain_rows = []
T = 5 if args.quick else 17
for regime in (("light", "medium") if "d" in args.parts else ()):
    versions = em.make_versions(regime, T, seed=0)
    size = versions[0].size
    p = strict_tolerance("FP16", versions)
    # Times decoding one FP16 copy from its bytes, for reference
    fp16_bytes = F.fp16_encode(versions[-1]).tobytes()
    fp16_times = []
    for _ in range(5):
        t1 = time.perf_counter()
        np.frombuffer(fp16_bytes, dtype=np.float16).astype(np.float32)
        fp16_times.append(time.perf_counter() - t1)
    for interval in ([1, 2, None] if args.quick else [1, 2, 4, 8, 16, None]):
        col = vd.VersionedColumn(p, keyframe_interval=interval, page_rows=PAGE_ROWS)
        for v in versions:
            col.append(v)
        total = sum(col.version_bytes(t) for t in range(T))
        total_z = sum(col.version_bytes(t, True) for t in range(T))
        worst_chain = max(col.read(t)[1] for t in range(T))
        t_worst = max(range(T), key=lambda t: col.read(t)[1])
        # Times decoding the longest chain from bit-packed bytes; plain unoptimised NumPy, so only the
        # growth with chain length is meaningful
        start = t_worst - worst_chain + 1
        stored = [[(lo, nbit, q.shape, bitpack.pack(q.reshape(-1), nbit) if nbit else b"")
                   for lo, nbit, q in col.versions[i][1]] for i in range(start, t_worst + 1)]
        times = []
        for _ in range(5):
            t1 = time.perf_counter()
            y = np.zeros(col.shape, dtype=np.float64)
            for pages in stored:
                r0 = 0
                for lo, nbit, shape, buf in pages:
                    n = shape[0] * shape[1]
                    q = bitpack.unpack(buf, nbit, n).reshape(shape) if nbit else np.zeros(shape)
                    y[r0:r0 + shape[0]] += lo + q * (2.0 * p)
                    r0 += shape[0]
            times.append(time.perf_counter() - t1)
        assert err(y, versions[t_worst].astype(np.float64))[0] <= p * (1 + 1e-9)
        chain_rows.append({"regime": regime, "versions": T, "keyframe_interval": interval if interval else "none",
                           "tolerance": p, "mean_bits_per_value": 8.0 * total / (T * size),
                           "mean_bits_per_value_zstd": 8.0 * total_z / (T * size),
                           "fp16_bits_per_value": 16,
                           "longest_chain": worst_chain,
                           "bits_read_for_longest_chain": 8.0 * col.read_bytes(t_worst) / size,
                           "bits_read_for_longest_chain_zstd": 8.0 * col.read_bytes(t_worst, True) / size,
                           "bits_read_for_latest": 8.0 * col.read_bytes(T - 1) / size,
                           "bits_read_for_latest_zstd": 8.0 * col.read_bytes(T - 1, True) / size,
                           "decode_seconds_longest_chain": float(np.median(times)),
                           "decode_seconds_fp16": float(np.median(fp16_times))})
        print("%-6s keyframe every %-4s: %.2f bits per value on average (%.2f with ZSTD) | longest chain %d reads %.1f bits"
              % (regime, interval, chain_rows[-1]["mean_bits_per_value"], chain_rows[-1]["mean_bits_per_value_zstd"],
                 worst_chain, chain_rows[-1]["bits_read_for_longest_chain"]))
if "d" in args.parts:
    util.write_csv(os.path.join(util.RAW, "exp5_version_chains%s.csv" % suffix), chain_rows)
util.write_json(os.path.join(util.RAW, "exp5_environment%s.json" % suffix),
                dict(util.environment(), page_rows=PAGE_ROWS, versions=N_VERSIONS, seeds=SEEDS, queries=N_QUERIES,
                     zstd=zstd_ctypes.version(), synthetic_items=N, synthetic_dim=D))
