"""Trains the 144-model collection used in Experiment 4.

NeurStore's 800 Hugging Face models (361 GB) could not be downloaded here, so we train small
models on scikit-learn's digits data instead. Singletons are trained independently from
different seeds and share no tensors with any other model, like unrelated models in a model hub.
Families are a base model plus versions fine-tuned from it (all layers slightly, only the last
layers, or only the output layer), so their members share similar or identical tensors.

Everything is seeded. Different BLAS libraries can change the last digits of the weights, so the
manifest stores a SHA-256 per model to compare against.

Usage: python3 build_model_zoo.py [--quick]
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mlp
from common import util

ARCHS = {"A": [64, 256, 128, 10], "B": [64, 512, 256, 10], "C": [64, 1024, 512, 10]}
ZOO_DIR = os.path.join(util.SCRATCH, "model_zoo")
MANIFEST = os.path.join(util.ROOT, "Datasets", "model_zoo_manifest.csv")

# Fine-tuned variants per family: (name, layers trained, learning rate, parent); parent None is the family base
VARIANTS = [
    ("full_light_1", None, 1e-4, None), ("full_light_2", None, 1e-4, None),
    ("full_light_3", None, 1e-4, None), ("full_light_4", None, 1e-4, None),
    ("full_medium_1", None, 1e-3, None), ("full_medium_2", None, 1e-3, None),
    ("last2_1", [1, 2], 3e-4, None), ("last2_2", [1, 2], 3e-4, None), ("last2_3", [1, 2], 3e-4, None),
    ("head_1", [2], 1e-3, None), ("head_2", [2], 1e-3, None), ("head_3", [2], 1e-3, None),
    ("gen2_light", None, 1e-4, "full_light_1"), ("gen2_medium", None, 1e-4, "full_medium_1"),
    ("full_heavy_1", None, 3e-3, None),
]
FINETUNE_EPOCHS = 3


# Saves a model's tensors as one .npz file in the scratch folder
def save(model_id, params):
    os.makedirs(ZOO_DIR, exist_ok=True)
    np.savez(os.path.join(ZOO_DIR, model_id + ".npz"), **{"t%d" % i: p for i, p in enumerate(params)})


# Loads a model's tensors in their original order
def load(model_id):
    with np.load(os.path.join(ZOO_DIR, model_id + ".npz")) as z:
        return [z["t%d" % i] for i in range(len(z.files))]


# Returns the SHA-256 of a model's float32 bytes, for the manifest
def digest(params):
    h = hashlib.sha256()
    for p in params:
        h.update(np.ascontiguousarray(p, dtype="<f4").tobytes())
    return h.hexdigest()


# Reads Datasets/model_zoo_manifest.csv as a list of dicts
def read_manifest():
    import csv
    with open(MANIFEST) as f:
        return list(csv.DictReader(f))


# Returns all models in a seeded random order in which every model comes after its parent
def ordered_models(manifest=None, seed=0):
    manifest = read_manifest() if manifest is None else manifest
    rng = np.random.default_rng(seed)
    order = [manifest[i] for i in rng.permutation(len(manifest))]
    placed, out = set(), []
    while order:
        rest = []
        for m in order:
            if not m["parent"] or m["parent"] in placed:
                out.append(m)
                placed.add(m["model_id"])
            else:
                rest.append(m)
        order = rest
    return out


# Trains every singleton and family for the three architectures and writes the manifest
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny collection for a smoke test")
    args = ap.parse_args()
    # The first n_family singletons of each architecture become family bases
    n_single = 3 if args.quick else 18
    n_family = 1 if args.quick else 2
    xtr, ytr, xte, yte = mlp.load_digits_split(seed=0)
    rows = []
    t0 = time.time()
    for arch, sizes in ARCHS.items():
        for s in range(n_single):
            mid = "%s_single_%02d" % (arch, s)
            p = mlp.train(mlp.init_params(sizes, seed=1000 * (ord(arch) - 64) + s), xtr, ytr,
                          epochs=20, lr=1e-3, seed=s)
            save(mid, p)
            e = mlp.evaluate(p, xte, yte)
            role = "base" if s < n_family else "singleton"
            rows.append({"model_id": mid, "arch": arch, "role": role,
                         "family": mid if role == "base" else "", "parent": "", "finetune": "",
                         "learning_rate": 1e-3, "epochs": 20, "parameters": sum(a.size for a in p),
                         "test_accuracy": e["accuracy"], "test_loss": e["loss"], "sha256": digest(p)})
            # Fine-tunes every variant of this family from the base or from its parent variant
            if role == "base":
                made = {}
                for vi, (vname, layers, lr, parent) in enumerate(VARIANTS):
                    start = p if parent is None else made[parent]
                    rng = np.random.default_rng(7000 + 100 * s + vi)
                    # Fine-tunes each variant on its own random half of the training data
                    sub = rng.choice(len(ytr), size=len(ytr) // 2, replace=False)
                    q = mlp.train(start, xtr[sub], ytr[sub], epochs=FINETUNE_EPOCHS, lr=lr,
                                  seed=50 + vi, trainable_layers=layers)
                    made[vname] = q
                    vid = "%s_fam%02d_%s" % (arch, s, vname)
                    save(vid, q)
                    e = mlp.evaluate(q, xte, yte)
                    rows.append({"model_id": vid, "arch": arch, "role": "variant", "family": mid,
                                 "parent": mid if parent is None else "%s_fam%02d_%s" % (arch, s, parent),
                                 "finetune": vname.rsplit("_", 1)[0] if vname[-1].isdigit() else vname,
                                 "learning_rate": lr, "epochs": FINETUNE_EPOCHS,
                                 "parameters": sum(a.size for a in q),
                                 "test_accuracy": e["accuracy"], "test_loss": e["loss"], "sha256": digest(q)})
        print("architecture %s done (%.0fs)" % (arch, time.time() - t0))
    if args.quick:
        util.write_csv(os.path.join(util.SCRATCH, "model_zoo_manifest_quick.csv"), rows)
    else:
        util.write_csv(MANIFEST, rows)
    total = sum(r["parameters"] for r in rows)
    print("%d models, %.1f M parameters, %.1f MB as float32, mean test accuracy %.4f"
          % (len(rows), total / 1e6, total * 4 / 1e6, np.mean([r["test_accuracy"] for r in rows])))


if __name__ == "__main__":
    main()
