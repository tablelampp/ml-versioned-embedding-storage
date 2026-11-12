"""Python re-implementation of NeurStore's delta quantization (Experiment 4).

Written from Section 4.2 and Algorithm 1 of the NeurStore paper and from the authors' C++ code
(github.com/neurdb/neurstore, commit 7f16d75), which we read but did not copy. Covers the storage
logic only: no PostgreSQL extension and no database throughput.

Where the paper and the released code differ, both behaviours are available.

Quantizers:
- "code": scale = range / (2^nbit - 1), round to nearest (LinearQuantization::linearAsymmetricQuantize)
- "paper_floor": scale = 2p, floor (Equation 3 / Algorithm 1 as printed)
- "paper_round": scale = 2p, value and zero point rounded to nearest (what the paper's text
  describes: "within the distance of p")

Base-selection rules:
- "paper": a tensor becomes a new base when the range of its delta is larger than the threshold
  tau (Section 4.2)
- "code": the released code decides at random, with probability 1 - exp(-(nbits - standard_nbits)),
  where standard_nbits comes from a hard-coded 0.16 (StandardNBitsStrategy)

The nearest base tensor is found by exact search over stored bases of the same size. The
authors use HNSW for speed; exact search finds the true nearest neighbour, so matching can only
be as good or better.
"""
import math

import numpy as np

# Header of the authors' DeltaQuantPacket (see serialize()): a fixed part plus one int32 per dimension
HEADER_FIXED = 64
HEADER_PER_DIM = 4
# Scale and zero point (two doubles) stored with each base tensor
INDEX_ENTRY_OVERHEAD = 16


# Returns hnswlib's level-0 link bytes per vertex, with M taken from the authors' table by dimension
def hnsw_link_bytes(dimension):
    if dimension <= 65536:
        m = 24
    elif dimension <= 589822:
        m = 12
    elif dimension <= 1048574:
        m = 6
    else:
        m = 4
    # Links, link count and label
    return 2 * m * 4 + 4 + 8


# Quantizes a tensor to 8 bits, linear asymmetric, as the released code does for base tensors
def quantize8(t):
    t = np.asarray(t, dtype=np.float64)
    lo, hi = float(t.min()), float(t.max())
    rng = hi - lo
    if rng == 0.0:
        return np.zeros(t.shape, dtype=np.uint8), 1.0, -lo
    scale = rng / 255.0
    zp = -lo / scale
    q = np.clip(np.rint(t / scale + zp), 0, 255).astype(np.uint8)
    return q, scale, zp


# Maps quantized values back to float64
def dequantize(q, scale, zp):
    return (q.astype(np.float64) - zp) * scale


# Mirrors BitUtil::computeBitWidth: ceil(log2(range / (2 * tolerance))), clamped to [1, 32]
def bit_width(rng, tolerance):
    if rng == 0.0:
        return 1
    return max(1, min(32, int(math.ceil(math.log2(rng / (2.0 * tolerance))))))


# Quantizes a delta with one of the three formulas; returns (q as uint32, scale, zero point, nbit,
# number of values that did not fit in nbit bits and were clipped)
def quantize_delta(delta, tolerance, quantizer="code"):
    lo, hi = float(delta.min()), float(delta.max())
    rng = hi - lo
    nbit = bit_width(rng, tolerance)
    qmax = (1 << nbit) - 1
    if rng == 0.0:
        return np.zeros(delta.shape, dtype=np.uint32), 1.0, -lo, nbit, 0
    if quantizer == "code":
        scale = rng / qmax
        zp = -lo / scale
        raw = np.rint(delta / scale + zp)
    elif quantizer == "paper_floor":
        scale = 2.0 * tolerance
        zp = math.floor(-lo / scale)
        raw = np.floor(delta / scale) + zp
    elif quantizer == "paper_round":
        scale = 2.0 * tolerance
        zp = float(np.rint(-lo / scale))
        raw = np.rint(delta / scale) + zp
    else:
        raise ValueError(quantizer)
    overflow = int(np.count_nonzero((raw > qmax) | (raw < 0)))
    q = np.clip(raw, 0, qmax).astype(np.uint32)
    return q, scale, float(zp), nbit, overflow


# Stores models tensor by tensor as quantized deltas against 8-bit base tensors, as NeurStore does
class NeurStorePy:
    def __init__(self, tolerance=2.0 ** -24, tau=0.16, rule="paper", quantizer="code", seed=0):
        self.p = float(tolerance)
        self.tau = float(tau)
        self.rule = rule
        self.quantizer = quantizer
        self.rng = np.random.default_rng(seed)
        # Base tensors per dimension, and the tensor records of each model
        self.bases = {}
        self.models = {}
        # The released code hard-codes 0.16 here
        self.standard_nbits = math.ceil(math.log2(0.16 / self.p))

    # Returns the index of the stored base of this size closest in L2 distance, or -1 if there is none
    def _nearest(self, dim, deq_self):
        best, best_d = -1, np.inf
        for i, b in enumerate(self.bases.get(dim, ())):
            d = float(np.square(b["deq"] - deq_self, dtype=np.float32).sum())
            if d < best_d:
                best, best_d = i, d
        return best

    # Decides whether a tensor becomes a new base: the paper's threshold, or the code's random rule
    def _new_base_wanted(self, delta_range):
        if self.rule == "paper":
            return delta_range > self.tau
        nbits = math.ceil(math.log2(delta_range / self.p)) if delta_range > 0 else 0
        if nbits <= self.standard_nbits:
            return False
        return self.rng.random() < 1.0 - math.exp(-(nbits - self.standard_nbits))

    # Saves a model's float32 tensors and returns one record per tensor (bit width, sizes, base used)
    def save_model(self, name, tensors):
        records, pending = [], []
        for t in tensors:
            shape = t.shape
            x = np.asarray(t, dtype=np.float64).reshape(-1)
            dim = x.size
            # Looks up the nearest base using the tensor's own 8-bit version, as the index does
            q8, s8, z8 = quantize8(x)
            own = dequantize(q8, s8, z8)
            base_id = self._nearest(dim, own.astype(np.float32)) if dim > 1 else -1
            new_base = base_id == -1
            if not new_base:
                b = self.bases[dim][base_id]
                base_val = dequantize(b["q"], b["scale"], b["zp"])
                delta = x - base_val
                if self._new_base_wanted(float(delta.max() - delta.min())):
                    new_base = True
            if new_base:
                # A new base gets a delta against its own 8-bit copy; like the authors' code, it is
                # inserted only after the whole model has been processed
                delta = x - own
                pending.append((dim, {"q": q8, "scale": s8, "zp": z8, "deq": own.astype(np.float32), "refs": 0}))
                base_ref = ("pending", len(pending) - 1)
            else:
                base_ref = ("stored", base_id)
            q, scale, zp, nbit, overflow = quantize_delta(delta, self.p, self.quantizer)
            records.append({"dim": dim, "shape": shape, "q": q, "scale": scale, "zp": zp, "nbit": nbit,
                            "base_ref": base_ref, "new_base": new_base, "overflow": overflow,
                            "delta_range": float(delta.max() - delta.min()),
                            "delta_bytes": HEADER_FIXED + HEADER_PER_DIM * len(shape) + (dim * nbit + 7) // 8})
        # Inserts the pending bases and points their records at them
        for r in records:
            kind, k = r.pop("base_ref")
            if kind == "pending":
                dim, entry = pending[k]
                self.bases.setdefault(dim, []).append(entry)
                r["base_id"] = len(self.bases[dim]) - 1
            else:
                r["base_id"] = k
            self.bases[r["dim"]][r["base_id"]]["refs"] += 1
        self.models[name] = records
        return records

    # Rebuilds a model's tensors; delta_bits=8 is the paper's flexible loading, which keeps only the
    # 8 most significant bits of each quantized delta
    def load_model(self, name, delta_bits=None):
        out = []
        for r in self.models[name]:
            b = self.bases[r["dim"]][r["base_id"]]
            base_val = dequantize(b["q"], b["scale"], b["zp"])
            q, scale, zp = r["q"], r["scale"], r["zp"]
            if delta_bits is not None and r["nbit"] > delta_bits:
                drop = r["nbit"] - delta_bits
                q = q >> np.uint32(drop)
                scale = scale * (1 << drop)
                zp = zp / (1 << drop)
            x = base_val + (q.astype(np.float64) - zp) * scale
            out.append(x.astype(np.float32).reshape(r["shape"]))
        return out

    # Returns the bytes of all base tensors: 8-bit values, scale and zero point, HNSW links
    def index_bytes(self):
        return sum(len(v) * (dim + INDEX_ENTRY_OVERHEAD + hnsw_link_bytes(dim)) for dim, v in self.bases.items())

    # Returns the bytes of all stored delta packets
    def delta_bytes(self):
        return sum(r["delta_bytes"] for recs in self.models.values() for r in recs)

    # Returns the total stored size
    def total_bytes(self):
        return self.index_bytes() + self.delta_bytes()

    # Returns the number of base tensors
    def n_bases(self):
        return sum(len(v) for v in self.bases.values())

    # Returns a model's delta bytes plus an equal share of every base tensor it references,
    # the paper's accounting for per-model ratios
    def per_model_bytes(self, name):
        total = 0.0
        for r in self.models[name]:
            b = self.bases[r["dim"]][r["base_id"]]
            total += r["delta_bytes"] + (r["dim"] + INDEX_ENTRY_OVERHEAD + hnsw_link_bytes(r["dim"])) / b["refs"]
        return total
