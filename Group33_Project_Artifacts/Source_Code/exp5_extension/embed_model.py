"""Versions of an embedding column from a model that is retrained (Experiment 5).

A 64-256-64-10 network is trained on the digits data; its second layer's 64 outputs, scaled to
unit length, embed an image. Each refresh continues training on a new bootstrap sample of the
training data (how embedding models get updated in practice) and re-embeds every item.

Items: the 1,797 digit images plus 8 one-pixel shifts of each (16,173 items).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exp4_neurstore"))
import mlp

SIZES = [64, 256, 64, 10]
# Learning rate and epochs of one refresh; "retrain" starts from new random weights instead
REGIMES = {"light": (1e-4, 1), "medium": (3e-4, 2), "heavy": (1e-3, 3), "retrain": (None, None)}


# Returns the items as (16173, 64) rows: every image plus its 8 one-pixel shifts
def items():
    from sklearn.datasets import load_digits
    img = (load_digits().images / 16.0).astype(np.float32)
    out = [img]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            s = np.zeros_like(img)
            ys = slice(max(dy, 0), 8 + min(dy, 0))
            xs = slice(max(dx, 0), 8 + min(dx, 0))
            yd = slice(max(-dy, 0), 8 + min(-dy, 0))
            xd = slice(max(-dx, 0), 8 + min(-dx, 0))
            s[:, ys, xs] = img[:, yd, xd]
            out.append(s)
    return np.concatenate(out).reshape(-1, 64)


# Embeds items with the first two layers and normalises each embedding to unit length
def embed(params, x):
    h = np.maximum(x @ params[0] + params[1], 0)
    z = h @ params[2] + params[3]
    return (z / np.linalg.norm(z, axis=1, keepdims=True)).astype(np.float32)


# Trains a model, then refreshes it n_versions - 1 times under the regime; returns one (items x 64)
# float32 array per version
def make_versions(regime, n_versions, seed=0):
    xtr, ytr, _, _ = mlp.load_digits_split(seed=0)
    x_items = items()
    params = mlp.train(mlp.init_params(SIZES, seed=seed), xtr, ytr, epochs=20, lr=1e-3, seed=seed)
    versions = [embed(params, x_items)]
    lr, epochs = REGIMES[regime]
    for t in range(1, n_versions):
        rng = np.random.default_rng(10_000 * seed + t)
        # Draws a bootstrap sample as the new data of this refresh
        sample = rng.choice(len(ytr), size=len(ytr), replace=True)
        if regime == "retrain":
            params = mlp.train(mlp.init_params(SIZES, seed=1000 * seed + t), xtr[sample], ytr[sample],
                               epochs=20, lr=1e-3, seed=t)
        else:
            params = mlp.train(params, xtr[sample], ytr[sample], epochs=epochs, lr=lr, seed=t)
        versions.append(embed(params, x_items))
    return versions
