"""Correctness tests for the building blocks of Experiments 3 to 5 (Experiment 1 has
exp1_bullion_deletion/test_minicol.py). Run: python3 tests/test_all.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..")
for d in ("", "exp3_bullion_sparse_delta", "exp4_neurstore", "exp5_extension"):
    sys.path.insert(0, os.path.join(SRC, d))

from common import bitpack, zstd_ctypes
import sliding_delta as sd
import neurstore_py as ns
import baselines as bl
import formats as F
import vdelta as vd


# Round-trips bit-packing at widths from 1 to 63
def test_bitpack():
    rng = np.random.default_rng(0)
    for width in (1, 3, 7, 8, 13, 20, 33, 63):
        v = rng.integers(0, 2 ** width, size=1001, dtype=np.uint64)
        b = bitpack.pack(v, width)
        assert len(b) == bitpack.packed_size(1001, width)
        assert np.array_equal(bitpack.unpack(b, width, 1001), v)


# Round-trips ZSTD through the ctypes binding
def test_zstd():
    data = bytes(np.random.default_rng(1).integers(0, 4, size=100_000, dtype=np.uint8))
    assert zstd_ctypes.decompress(zstd_ctypes.compress(data), len(data)) == data


# Round-trips sliding lists, including an empty list and one of another length
def test_sliding_delta():
    rng = np.random.default_rng(2)
    rows, cur = [], rng.integers(1, 10 ** 6, size=64, dtype=np.int64)
    for i in range(300):
        if i % 50 == 0:
            cur = rng.integers(1, 10 ** 6, size=64, dtype=np.int64)
        else:
            k = int(rng.integers(0, 5))
            if k:
                cur = np.concatenate((rng.integers(1, 10 ** 6, size=k, dtype=np.int64), cur[:64 - k]))
        rows.append(cur)
    rows.append(np.zeros(0, dtype=np.int64))
    rows.append(rng.integers(1, 10 ** 6, size=7, dtype=np.int64))
    meta, data, stats = sd.encode(rows)
    back = sd.decode(meta, data)
    assert len(back) == len(rows) and all(np.array_equal(a, b) for a, b in zip(back, rows))
    assert stats["delta_rows"] > 200


# Checks that a lightly fine-tuned model reuses the stored bases and stays within the tolerance
def test_neurstore_error_bound():
    rng = np.random.default_rng(3)
    base = [rng.standard_normal((64, 32)).astype(np.float32) * 0.1, rng.standard_normal(32).astype(np.float32) * 0.1]
    tuned = [t + rng.standard_normal(t.shape).astype(np.float32) * 1e-3 for t in base]
    p = 2.0 ** -24
    store = ns.NeurStorePy(tolerance=p)
    store.save_model("base", base)
    recs = store.save_model("tuned", tuned)
    assert not any(r["new_base"] for r in recs), "a lightly changed model must reuse the stored base tensors"
    for name, ref in (("base", base), ("tuned", tuned)):
        for a, b in zip(store.load_model(name), ref):
            # Allows 10% slack for rounding to float32
            assert np.abs(a.astype(np.float64) - b).max() <= 1.1 * p
    assert store.per_model_bytes("tuned") < store.per_model_bytes("base") * 1.2


# Checks the ELF-style error bound; some values are above 1 and become exceptions
def test_elf_style():
    x = (np.random.default_rng(4).standard_normal(5000) * 0.6).astype(np.float32)
    e = bl.elf_encode(x)
    assert np.abs(bl.elf_decode(e).astype(np.float64) - x).max() <= 2.0 ** -24


# Checks the error of FP16, BF16 and FP8, that decoding is stable, and FP8 saturation at 448
def test_fixed_formats():
    x = np.random.default_rng(5).standard_normal((2000, 16)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    limits = {"FP16": 2.0 ** -11, "BF16": 2.0 ** -8, "FP8": 2.0 ** -4}
    for name, (enc, dec, _) in F.FIXED.items():
        y = dec(enc(x))
        assert np.abs(y - x).max() <= limits[name], name
        assert np.array_equal(dec(enc(y)), y), name
    assert F.fp8_decode(F.fp8_encode(np.array([1.0, -0.5, 0.0, 448.0, 1000.0], dtype=np.float32))).tolist() == \
        [1.0, -0.5, 0.0, 448.0, 448.0]


# Checks the error bound, chain length and real packed sizes of a 10-version chain with keyframes every 4
def test_versioned_column():
    rng = np.random.default_rng(6)
    x = rng.standard_normal((3000, 16))
    p = 1e-3
    col = vd.VersionedColumn(p, keyframe_interval=4, page_rows=512)
    versions = []
    for _ in range(10):
        versions.append(x.copy())
        col.append(x)
        x = x + rng.standard_normal(x.shape) * 0.002
    for t, v in enumerate(versions):
        y, chain = col.read(t)
        assert np.abs(y - v).max() <= p * (1 + 1e-9), "error bound broken at version %d" % t
        assert chain <= 4
        assert vd.pack_roundtrip_ok(col.versions[t][1])
    assert col.version_bytes(1) < col.version_bytes(0)


# Runs every test_* function in name order
if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok ", name)
    print("all tests passed")
