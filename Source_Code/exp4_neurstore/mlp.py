"""Small NumPy MLP (ReLU, softmax, Adam) for the model collection.

The Hugging Face models from the NeurStore paper could not be downloaded here, so we train our
own. Freezing layers during fine-tuning produces models that share identical or similar tensors,
which is the case NeurStore targets.
"""
import numpy as np


# Loads scikit-learn's 8x8 digits (1,797 images, 10 classes) and returns a stratified train/test split
def load_digits_split(seed=0, test_fraction=0.3):
    from sklearn.datasets import load_digits
    d = load_digits()
    x = (d.data / 16.0).astype(np.float32)
    y = d.target.astype(np.int64)
    rng = np.random.default_rng(seed)
    test = np.zeros(len(y), dtype=bool)
    for c in range(10):
        idx = rng.permutation(np.flatnonzero(y == c))
        test[idx[: int(round(test_fraction * idx.size))]] = True
    return x[~test], y[~test], x[test], y[test]


# Initialises He-scaled weights and zero biases for the given layer sizes
def init_params(sizes, seed):
    rng = np.random.default_rng(seed)
    params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        w = (rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)).astype(np.float32)
        params += [w, np.zeros(fan_out, dtype=np.float32)]
    return params


# Returns the logits, computed in float32 like a normal inference runtime
def forward(params, x):
    h = x.astype(np.float32)
    n_layers = len(params) // 2
    for i in range(n_layers):
        h = h @ params[2 * i].astype(np.float32) + params[2 * i + 1].astype(np.float32)
        if i < n_layers - 1:
            np.maximum(h, 0, out=h)
    return h


# Returns test accuracy, mean cross-entropy loss and the predicted classes
def evaluate(params, x, y):
    logits = forward(params, x).astype(np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    pred = logits.argmax(axis=1)
    return {"accuracy": float((pred == y).mean()), "loss": float(-logp[np.arange(len(y)), y].mean()), "pred": pred}


# Trains a copy of params with Adam on mini-batches; trainable_layers lists the layers to update (None = all)
def train(params, x, y, epochs, lr, seed, batch=32, trainable_layers=None):
    rng = np.random.default_rng(seed)
    params = [p.copy() for p in params]
    n_layers = len(params) // 2
    trainable = set(range(n_layers)) if trainable_layers is None else set(trainable_layers)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            idx = order[s:s + batch]
            # Runs the forward pass and keeps every layer's activation for backprop
            acts = [x[idx]]
            h = x[idx]
            for i in range(n_layers):
                h = h @ params[2 * i] + params[2 * i + 1]
                if i < n_layers - 1:
                    h = np.maximum(h, 0)
                acts.append(h)
            # Computes the softmax cross-entropy gradient with respect to the logits
            z = acts[-1] - acts[-1].max(axis=1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=1, keepdims=True)
            p[np.arange(len(idx)), y[idx]] -= 1
            g = p / len(idx)
            t += 1
            lowest = min(trainable)
            # Backpropagates with Adam updates and stops below the lowest trainable layer
            for i in reversed(range(n_layers)):
                gw = acts[i].T @ g
                gb = g.sum(axis=0)
                if i > lowest:
                    g = (g @ params[2 * i].T) * (acts[i] > 0)
                if i in trainable:
                    for k, grad in ((2 * i, gw), (2 * i + 1, gb)):
                        m[k] = b1 * m[k] + (1 - b1) * grad
                        v[k] = b2 * v[k] + (1 - b2) * grad * grad
                        mh = m[k] / (1 - b1 ** t)
                        vh = v[k] / (1 - b2 ** t)
                        params[k] = (params[k] - lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)
                if i <= lowest:
                    break
    return params
