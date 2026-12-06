"""Error-bounded storage for versions of an embedding column (our extension).

Both encoders guarantee a maximum absolute error p per value. UQ (uq_encode) quantizes the
values themselves. DQ (VersionedColumn) stores each version as the uniformly quantized difference
from the previous version as a reader decodes it, so errors do not add up along the chain; every
K-th version is a UQ keyframe, so a read follows at most K - 1 deltas.

Values are grouped in pages of page_rows rows, each with its own minimum and bit width, so pages
that change little need fewer bits (NeurStore's adaptive bit width, per page instead of per
tensor). q = round((x - min) / 2p) keeps |error| <= p, and a page uses bit_length(max q) bits per
value; unlike the formula printed in the NeurStore paper, this always fits and meets the bound.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import bitpack, zstd_ctypes

# Per-page header: float64 minimum, uint8 bit width and 3 bytes of padding
PAGE_HEADER = 12


# Quantizes a 2-D array page by page with step 2p; returns a list of (minimum, nbit, q as uint32)
def _encode_pages(x, p, page_rows):
    step = 2.0 * p
    pages = []
    for r0 in range(0, x.shape[0], page_rows):
        block = np.asarray(x[r0:r0 + page_rows], dtype=np.float64)
        lo = float(block.min())
        q = np.rint((block - lo) / step).astype(np.uint32)
        # A constant page needs 0 bits
        nbit = int(q.max()).bit_length()
        pages.append((lo, nbit, q))
    return pages


# Rebuilds the float64 array from its pages
def _decode_pages(pages, p, shape):
    step = 2.0 * p
    out = np.empty(shape, dtype=np.float64)
    r0 = 0
    for lo, nbit, q in pages:
        out[r0:r0 + q.shape[0]] = lo + q.astype(np.float64) * step
        r0 += q.shape[0]
    return out


# Returns the stored size of the pages: bit-packed, or with entropy=True byte-aligned + ZSTD
# (each page takes whichever of the two is smaller)
def pages_bytes(pages, entropy=False):
    total = 0
    for lo, nbit, q in pages:
        if entropy:
            width = 1 if nbit <= 8 else (2 if nbit <= 16 else 4)
            raw = q.astype({1: np.uint8, 2: "<u2", 4: "<u4"}[width]).tobytes()
            total += PAGE_HEADER + min(len(zstd_ctypes.compress(raw, 3)), bitpack.packed_size(q.size, nbit))
        else:
            total += PAGE_HEADER + bitpack.packed_size(q.size, nbit)
    return total


# Bit-packs and unpacks every page for real, so the tests back the sizes pages_bytes() reports
def pack_roundtrip_ok(pages):
    for lo, nbit, q in pages:
        if nbit == 0:
            continue
        buf = bitpack.pack(q.reshape(-1), nbit)
        if len(buf) != bitpack.packed_size(q.size, nbit):
            return False
        if not np.array_equal(bitpack.unpack(buf, nbit, q.size), q.reshape(-1).astype(np.uint64)):
            return False
    return True


# Encodes one version on its own (UQ)
def uq_encode(x, p, page_rows=1024):
    return _encode_pages(x, p, page_rows)


# Decodes a UQ version
def uq_decode(pages, p, shape):
    return _decode_pages(pages, p, shape)


# Stores a chain of versions of one embedding column as keyframes plus deltas (DQ)
class VersionedColumn:

    def __init__(self, p, keyframe_interval=10, page_rows=1024):
        self.p = float(p)
        # An interval of 1 makes every version a keyframe; None makes only the first one
        self.k = keyframe_interval
        self.page_rows = page_rows
        # Each version is ("key" or "delta", pages)
        self.versions = []
        # The last version exactly as a reader will decode it
        self._last = None
        self.shape = None

    # Appends a version as a keyframe or as a delta against the last decoded version
    def append(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.shape = x.shape
        t = len(self.versions)
        is_key = t == 0 or (self.k is not None and t % self.k == 0)
        if is_key:
            pages = _encode_pages(x, self.p, self.page_rows)
            self._last = _decode_pages(pages, self.p, x.shape)
            self.versions.append(("key", pages))
        else:
            pages = _encode_pages(x - self._last, self.p, self.page_rows)
            self._last = self._last + _decode_pages(pages, self.p, x.shape)
            self.versions.append(("delta", pages))
        return self.versions[-1]

    # Decodes version t from its keyframe forward; returns (values, number of stored versions read)
    def read(self, t):
        start = t
        while self.versions[start][0] != "key":
            start -= 1
        out = _decode_pages(self.versions[start][1], self.p, self.shape)
        for i in range(start + 1, t + 1):
            out += _decode_pages(self.versions[i][1], self.p, self.shape)
        return out, t - start + 1

    # Returns the stored size of version t alone
    def version_bytes(self, t, entropy=False):
        return pages_bytes(self.versions[t][1], entropy)

    # Returns the bytes read to decode version t, back to and including its keyframe
    def read_bytes(self, t, entropy=False):
        start = t
        while self.versions[start][0] != "key":
            start -= 1
        return sum(self.version_bytes(i, entropy) for i in range(start, t + 1))
