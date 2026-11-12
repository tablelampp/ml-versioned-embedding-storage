"""Baseline compressors for Experiment 4.

- zstd: ZSTD level 3 on the float32 bytes (the real library, same 1.5.5 as the paper).
- elf_style: our re-implementation of the exponent-removal idea NeurStore attributes to ELF. A
  float32 x with |x| < 1 maps to |x| + 1 in [1, 2), whose exponent is constant, so only the sign
  and 23 fraction bits are kept (24 bits). Values with |x| >= 1 go to an exception table
  unchanged. Error <= 2^-24. Not the ELF authors' code.
- uniform: error-bounded uniform quantization of the tensor itself (no base, no delta) at the same
  tolerance, used as an ablation to see what the delta against a base adds.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import zstd_ctypes


# Returns the ZSTD-compressed size of all tensors' float32 bytes
def zstd_bytes(tensors, level=3):
    blob = b"".join(np.ascontiguousarray(t, dtype="<f4").tobytes() for t in tensors)
    return len(zstd_ctypes.compress(blob, level))


# Encodes a tensor ELF-style: 3 bytes (sign + fraction of |x| + 1) per value below 1, exceptions kept as float32
def elf_encode(t):
    x = np.ascontiguousarray(t, dtype=np.float32).reshape(-1)
    small = np.abs(x) < 1.0
    y = (np.abs(x[small]).astype(np.float32) + np.float32(1.0)).view(np.uint32)
    frac = y & np.uint32(0x7FFFFF)
    sign = (x[small] < 0).astype(np.uint32) << np.uint32(23)
    code = (frac | sign).astype("<u4")
    packed = code.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()  # 3 bytes per value
    exc_idx = np.flatnonzero(~small).astype("<u4")
    return {"n": x.size, "packed": packed, "exc_idx": exc_idx.tobytes(), "exc_val": x[~small].astype("<f4").tobytes()}


# Decodes an elf_encode() record back to float32
def elf_decode(e):
    n = e["n"]
    exc_idx = np.frombuffer(e["exc_idx"], dtype="<u4")
    out = np.empty(n, dtype=np.float32)
    small = np.ones(n, dtype=bool)
    small[exc_idx] = False
    b = np.frombuffer(e["packed"], dtype=np.uint8).reshape(-1, 3)
    code = np.zeros((b.shape[0], 4), dtype=np.uint8)
    code[:, :3] = b
    code = code.view("<u4").reshape(-1)
    y = ((code & np.uint32(0x7FFFFF)) | np.uint32(0x3F800000)).view(np.float32) - np.float32(1.0)
    y[(code >> np.uint32(23)) & np.uint32(1) == 1] *= np.float32(-1.0)
    out[small] = y
    out[exc_idx] = np.frombuffer(e["exc_val"], dtype="<f4")
    return out


# Returns the stored size of an elf_encode() record, including a 16-byte header
def elf_bytes(e):
    return 16 + len(e["packed"]) + len(e["exc_idx"]) + len(e["exc_val"])


# Returns the bits per value needed to quantize the tensor itself with error <= tolerance
def uniform_bits(t, tolerance):
    x = np.asarray(t, dtype=np.float64)
    rng = float(x.max() - x.min())
    if rng == 0.0:
        return 1
    return max(1, min(32, int(np.ceil(np.log2(rng / (2.0 * tolerance) + 1)))))
