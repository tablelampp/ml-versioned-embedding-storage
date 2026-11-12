"""Experiment 4: NeurStore delta quantization at small scale.

Published results (NeurStore, Section 6):
  * compression ratio 1.38x on 800 models, vs 1.32x (ELF), 1.18x (ZFP), 1.10x (ZSTD)
  * a similarity threshold of 0.16 gives the best ratio (Figure 10a)
  * accuracy is unchanged at the default tolerance and degrades at large tolerances (Figure 12)
  * loading only 8 bits of each delta ("flexible loading") saves 8.4 bits per weight on average
    and keeps >95% of models within a 1% accuracy change

Runs on our 144-model collection (build_model_zoo.py) with our re-implementation
(neurstore_py.py), which crosscheck_authors_core.py shows makes the same decisions as the
authors' classes on these tensors.

Usage: python3 run_exp4.py [--quick]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import baselines as bl
import build_model_zoo as zoo
import mlp
import neurstore_py as ns
from common import util, zstd_ctypes

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
# The paper's default tolerance (5.96e-8) and similarity threshold
P0 = 2.0 ** -24
TAU0 = 0.16
suffix = "_quick" if args.quick else ""

manifest = zoo.read_manifest()
# The quick run keeps one family and a few singletons per architecture
if args.quick:
    keep = [m for m in manifest if m["family"].endswith("single_00") or m["model_id"].endswith(("single_02", "single_03"))]
    manifest = keep
# Loads every model and evaluates it before compression
by_id = {m["model_id"]: m for m in manifest}
_, _, xte, yte = mlp.load_digits_split(seed=0)
weights = {m["model_id"]: zoo.load(m["model_id"]) for m in manifest}
raw_bytes = {k: sum(t.size * 4 for t in v) for k, v in weights.items()}
base_eval = {k: mlp.evaluate(v, xte, yte) for k, v in weights.items()}
print("%d models, %.1f MB raw" % (len(manifest), sum(raw_bytes.values()) / 1e6))


# Labels a model by fine-tuning kind for the per-kind tables
def kind(m):
    return m["finetune"] if m["role"] == "variant" else "unrelated or base"


# Saves the models in order into a fresh store; snapshots records (index, delta, bases) after given model counts
def build_store(models, tolerance=P0, tau=TAU0, rule="paper", quantizer="code", seed=0, snapshots=()):
    store = ns.NeurStorePy(tolerance=tolerance, tau=tau, rule=rule, quantizer=quantizer, seed=seed)
    snaps = {}
    for i, m in enumerate(models, 1):
        store.save_model(m["model_id"], weights[m["model_id"]])
        if i in snapshots:
            snaps[i] = (store.index_bytes(), store.delta_bytes(), store.n_bases())
    return store, snaps


# Computes the per-model baselines once, since they do not depend on the save order
t0 = time.time()
zstd_b, elf_b, uni_b = {}, {}, {}
elf_max_err = 0.0
for k, params in weights.items():
    zstd_b[k] = bl.zstd_bytes(params)
    enc = [bl.elf_encode(t) for t in params]
    elf_b[k] = sum(bl.elf_bytes(e) for e in enc)
    for e, t in zip(enc, params):
        elf_max_err = max(elf_max_err, float(np.abs(bl.elf_decode(e).astype(np.float64) - t.reshape(-1)).max()))
    uni_b[k] = sum(64 + (t.size * bl.uniform_bits(t, P0) + 7) // 8 for t in params)
print("baselines done in %.0fs, ELF-style max error / 2^-24 = %.3f" % (time.time() - t0, elf_max_err / P0))

# Measures storage as the collection grows, over several save orders (cf. Figures 8c and 9a)
sizes = [len(manifest) // 4 * i for i in (1, 2, 3)] + [len(manifest)]
scaling, per_model = [], []
for seed in range(2 if args.quick else 5):
    order = zoo.ordered_models(manifest, seed=seed)
    store, snaps = build_store(order, snapshots=sizes)
    for n in sizes:
        ids = [m["model_id"] for m in order[:n]]
        raw = sum(raw_bytes[i] for i in ids)
        idx_b, delta_b, n_bases = snaps[n]
        for method, b in (("raw float32", raw), ("ZSTD", sum(zstd_b[i] for i in ids)),
                          ("ELF-style", sum(elf_b[i] for i in ids)),
                          ("uniform quantization", sum(uni_b[i] for i in ids)),
                          ("NeurStore (re-impl.)", idx_b + delta_b)):
            scaling.append({"order_seed": seed, "models": n, "method": method, "bytes": b,
                            "compression_ratio": raw / b,
                            "index_bytes": idx_b if method.startswith("Neur") else "",
                            "delta_bytes": delta_b if method.startswith("Neur") else "",
                            "base_tensors": n_bases if method.startswith("Neur") else ""})
    if seed == 0:
        # Records per-model ratios, sharing each base tensor out among the models that use it
        for m in order:
            i = m["model_id"]
            recs = store.models[i]
            per_model.append({"model_id": i, "arch": m["arch"], "kind": kind(m), "raw_bytes": raw_bytes[i],
                              "ratio_zstd": raw_bytes[i] / zstd_b[i], "ratio_elf_style": raw_bytes[i] / elf_b[i],
                              "ratio_uniform": raw_bytes[i] / uni_b[i],
                              "ratio_neurstore": raw_bytes[i] / store.per_model_bytes(i),
                              "tensors": len(recs), "new_base_tensors": sum(r["new_base"] for r in recs),
                              "mean_delta_bits": float(np.average([r["nbit"] for r in recs], weights=[r["dim"] for r in recs])),
                              "max_delta_range": max(r["delta_range"] for r in recs)})
        main_store = store
    last = [r for r in scaling if r["order_seed"] == seed and r["models"] == sizes[-1]]
    print("order %d: " % seed + " | ".join("%s %.3fx" % (r["method"], r["compression_ratio"]) for r in last[1:]))
util.write_csv(os.path.join(util.RAW, "exp4_storage_scaling%s.csv" % suffix), scaling)
util.write_csv(os.path.join(util.RAW, "exp4_per_model%s.csv" % suffix), per_model)

# Measures the cost of storing an exact copy of a model that is already stored
dup = []
for arch in ("A", "B", "C"):
    mid = "%s_single_05" % arch if not args.quick else "%s_single_02" % arch
    st = ns.NeurStorePy(tolerance=P0, tau=TAU0)
    st.save_model("first", weights[mid])
    st.save_model("copy", weights[mid])
    copy_bytes = sum(r["delta_bytes"] for r in st.models["copy"])
    dup.append({"model_id": mid, "raw_bytes": raw_bytes[mid], "first_bytes": st.total_bytes() - copy_bytes,
                "copy_bytes": copy_bytes, "copy_new_bases": sum(r["new_base"] for r in st.models["copy"]),
                "copy_bits_per_weight": 8.0 * copy_bytes / (raw_bytes[mid] / 4),
                "copy_ratio": raw_bytes[mid] / copy_bytes})
    print("exact copy of %s: %.2f bits per weight (%.2fx)" % (mid, dup[-1]["copy_bits_per_weight"], dup[-1]["copy_ratio"]))
util.write_csv(os.path.join(util.RAW, "exp4_duplicate_model%s.csv" % suffix), dup)

# Sweeps the similarity threshold (cf. Figure 10a)
default_order = zoo.ordered_models(manifest, seed=0)
total_raw = sum(raw_bytes.values())
family_ids = [m for m in default_order if m["family"]]
tau_rows = []
for tau in ([0.01, 0.16, 1.28] if args.quick else [0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56]):
    for subset, models in (("all models", default_order), ("families only", family_ids)):
        st, _ = build_store(models, tau=tau)
        raw = sum(raw_bytes[m["model_id"]] for m in models)
        tau_rows.append({"tau": tau, "subset": subset, "models": len(models), "index_bytes": st.index_bytes(),
                         "delta_bytes": st.delta_bytes(), "base_tensors": st.n_bases(),
                         "compression_ratio": raw / st.total_bytes()})
    print("tau %.4f: all %.3fx (%d bases) | families %.3fx (%d bases)"
          % (tau, tau_rows[-2]["compression_ratio"], tau_rows[-2]["base_tensors"],
             tau_rows[-1]["compression_ratio"], tau_rows[-1]["base_tensors"]))
util.write_csv(os.path.join(util.RAW, "exp4_tau_sweep%s.csv" % suffix), tau_rows)

# Sweeps the tolerance for storage and accuracy (cf. Figure 12) and checks whether the error stays
# within the tolerance for all three quantization formulas
TOLS = [P0, 1e-4, 1e-2] if args.quick else [P0, 1e-6, 1e-5, 1e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1]
tol_rows, err_rows = [], []
for tol in TOLS:
    for quantizer in ("code", "paper_floor", "paper_round"):
        st, _ = build_store(default_order, tolerance=tol, quantizer=quantizer)
        worst = {}
        for m in default_order:
            i = m["model_id"]
            for r, t in zip(st.models[i], weights[i]):
                b = st.bases[r["dim"]][r["base_id"]]
                rec = ns.dequantize(b["q"], b["scale"], b["zp"]) + (r["q"].astype(np.float64) - r["zp"]) * r["scale"]
                e = float(np.abs(rec - t.reshape(-1)).max()) / tol
                w = worst.setdefault(r["nbit"], [0.0, 0, 0])
                w[0] = max(w[0], e)
                w[1] += 1
                w[2] += r["overflow"]
        for nbit, (e, n, ov) in sorted(worst.items()):
            err_rows.append({"tolerance": tol, "quantizer": quantizer, "nbit": nbit, "tensors": n,
                             "max_error_over_tolerance": e, "values_not_fitting_in_nbit": ov})
        if quantizer != "code":
            continue
        for m in default_order:
            i = m["model_id"]
            ev = mlp.evaluate(st.load_model(i), xte, yte)
            tol_rows.append({"tolerance": tol, "model_id": i, "arch": m["arch"], "kind": kind(m),
                             "stored_bytes": st.per_model_bytes(i), "raw_bytes": raw_bytes[i],
                             "accuracy_original": base_eval[i]["accuracy"], "accuracy_compressed": ev["accuracy"],
                             "abs_accuracy_change": abs(ev["accuracy"] - base_eval[i]["accuracy"]),
                             "loss_original": base_eval[i]["loss"], "loss_compressed": ev["loss"],
                             "predictions_changed": int((ev["pred"] != base_eval[i]["pred"]).sum()),
                             "test_samples": len(yte)})
        sub = [r for r in tol_rows if r["tolerance"] == tol]
        print("tolerance %.2e: ratio %.3fx | mean |acc change| %.4f%% | max %.3f%% | models with any changed prediction %d/%d"
              % (tol, total_raw / st.total_bytes(), 100 * np.mean([r["abs_accuracy_change"] for r in sub]),
                 100 * max(r["abs_accuracy_change"] for r in sub),
                 sum(r["predictions_changed"] > 0 for r in sub), len(sub)))
        tol_rows[-1]["collection_ratio"] = total_raw / st.total_bytes()
util.write_csv(os.path.join(util.RAW, "exp4_tolerance_sweep%s.csv" % suffix), tol_rows,
               fieldnames=list(tol_rows[0].keys()) + ["collection_ratio"])
util.write_csv(os.path.join(util.RAW, "exp4_error_bound%s.csv" % suffix), err_rows)

# Loads every model with only the 8 most significant bits of each delta (flexible loading)
flex_rows, bit_rows = [], []
for m in default_order:
    i = m["model_id"]
    full = main_store.load_model(i)
    part = main_store.load_model(i, delta_bits=8)
    ev = mlp.evaluate(part, xte, yte)
    evf = mlp.evaluate(full, xte, yte)
    max_dev = max(float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) for a, b in zip(part, weights[i]))
    flex_rows.append({"model_id": i, "arch": m["arch"], "kind": kind(m),
                      "accuracy_original": base_eval[i]["accuracy"], "accuracy_full_loading": evf["accuracy"],
                      "accuracy_flexible_8bit": ev["accuracy"],
                      "abs_accuracy_change_full": abs(evf["accuracy"] - base_eval[i]["accuracy"]),
                      "abs_accuracy_change_flexible": abs(ev["accuracy"] - base_eval[i]["accuracy"]),
                      "predictions_changed_flexible": int((ev["pred"] != base_eval[i]["pred"]).sum()),
                      "max_weight_deviation_flexible": max_dev, "test_samples": len(yte)})
    for ti, r in enumerate(main_store.models[i]):
        bit_rows.append({"model_id": i, "tensor": ti, "values": r["dim"], "stored_bits": r["nbit"],
                         "loaded_bits": min(8, r["nbit"]), "saved_bits": r["nbit"] - min(8, r["nbit"])})
w = np.array([r["values"] for r in bit_rows], dtype=float)
sv = np.array([r["saved_bits"] for r in bit_rows], dtype=float)
print("flexible loading: mean saved bits per tensor %.2f (weighted by size %.2f) | models within 1%% accuracy: %d/%d | "
      "max weight deviation %.2e"
      % (sv.mean(), (sv * w).sum() / w.sum(), sum(r["abs_accuracy_change_flexible"] <= 0.01 for r in flex_rows),
         len(flex_rows), max(r["max_weight_deviation_flexible"] for r in flex_rows)))
util.write_csv(os.path.join(util.RAW, "exp4_flexible_loading%s.csv" % suffix), flex_rows)
util.write_csv(os.path.join(util.RAW, "exp4_flexible_bits%s.csv" % suffix), bit_rows)

# Measures how the ratio depends on the share of related models in the collection
share_rows = []
singles = [m for m in manifest if m["role"] == "singleton"]
variants = [m for m in manifest if m["role"] == "variant"]
N_CORPUS = 12 if args.quick else 48
for share in (0.0, 0.25, 0.5, 0.75, 1.0):
    for rep in range(2 if args.quick else 5):
        rng = np.random.default_rng(900 + rep)
        n_rel = min(int(round(share * N_CORPUS)), len(variants))
        chosen = [variants[k] for k in rng.choice(len(variants), size=n_rel, replace=False)]
        # Adds the base model and parent of each chosen variant
        need = {m["family"] for m in chosen} | {m["parent"] for m in chosen}
        related = [by_id[i] for i in sorted(need)] + chosen
        related = list({m["model_id"]: m for m in related}.values())
        n_single = min(max(0, N_CORPUS - len(related)), len(singles))
        unrelated = [singles[k] for k in rng.choice(len(singles), size=n_single, replace=False)]
        corpus = zoo.ordered_models(related + unrelated, seed=rep)
        st, _ = build_store(corpus)
        raw = sum(raw_bytes[m["model_id"]] for m in corpus)
        share_rows.append({"target_share_related": share, "rep": rep, "models": len(corpus),
                           "related_models": len(related),
                           "actual_share_related": len(related) / len(corpus),
                           "ratio_neurstore": raw / st.total_bytes(),
                           "ratio_elf_style": raw / sum(elf_b[m["model_id"]] for m in corpus),
                           "ratio_zstd": raw / sum(zstd_b[m["model_id"]] for m in corpus)})
    sub = [r for r in share_rows if r["target_share_related"] == share]
    print("related share %.2f: NeurStore %.3fx | ELF-style %.3fx | ZSTD %.3fx"
          % (share, np.median([r["ratio_neurstore"] for r in sub]), np.median([r["ratio_elf_style"] for r in sub]),
             np.median([r["ratio_zstd"] for r in sub])))
util.write_csv(os.path.join(util.RAW, "exp4_related_share%s.csv" % suffix), share_rows)

# Compares the paper's threshold rule with the randomised rule of the released code
rule_rows = []
for rule in ("paper", "code"):
    for seed in range(1 if rule == "paper" else (2 if args.quick else 5)):
        st, _ = build_store(default_order, rule=rule, seed=seed)
        rule_rows.append({"rule": rule, "seed": seed, "base_tensors": st.n_bases(),
                          "compression_ratio": total_raw / st.total_bytes()})
        print("rule %-5s seed %d: %.4fx, %d base tensors" % (rule, seed, rule_rows[-1]["compression_ratio"], st.n_bases()))
util.write_csv(os.path.join(util.RAW, "exp4_rule_comparison%s.csv" % suffix), rule_rows)

util.write_json(os.path.join(util.RAW, "exp4_environment%s.json" % suffix),
                dict(util.environment(), models=len(manifest), default_tolerance=P0, default_tau=TAU0,
                     zstd=zstd_ctypes.version(), elf_style_max_error=elf_max_err,
                     raw_megabytes=total_raw / 1e6))
