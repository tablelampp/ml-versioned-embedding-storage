"""Fixed low-precision formats Bullion proposes for embeddings (Section 2.4, Figure 6).

FP16, BF16 and FP8, all with round-to-nearest. FP8 uses the E4M3 layout from Figure 6 of the
paper (1 sign, 4 exponent, 3 fraction bits).
"""
import numpy as np


# Rounds to IEEE half precision (1 sign, 5 exponent, 10 fraction bits)
def fp16_encode(x):
    return np.asarray(x, dtype=np.float32).astype(np.float16)


# Widens FP16 back to float32
def fp16_decode(h):
    return h.astype(np.float32)


# Rounds to BF16 (1 sign, 8 exponent, 7 fraction bits), the upper half of a float32
def bf16_encode(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    # Rounds to nearest, ties to even, on the 16 dropped bits
    r = (u + np.uint64(0x7FFF) + ((u >> np.uint64(16)) & np.uint64(1))) >> np.uint64(16)
    return r.astype(np.uint16)


# Widens BF16 back to float32
def bf16_decode(b):
    return (b.astype(np.uint32) << np.uint32(16)).view(np.float32)


# Lists the value of each positive FP8 E4M3 code (1 sign, 4 exponent with bias 7, 3 fraction bits)
def _e4m3_table():
    vals = []
    for code in range(128):
        e, m = code >> 3, code & 7
        if e == 15 and m == 7:
            vals.append(np.nan)  # Reserved for NaN
        elif e == 0:
            vals.append(m / 8.0 * 2.0 ** -6)  # Subnormal
        else:
            vals.append((1 + m / 8.0) * 2.0 ** (e - 7))
    return np.array(vals, dtype=np.float64)


_E4M3 = _e4m3_table()
# Finite positive values in increasing order, 0 to 448
_E4M3_FINITE = _E4M3[:127]


# Rounds to the nearest E4M3 value, saturating at 448, and sets the sign bit
def fp8_encode(x):
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), _E4M3_FINITE[-1])
    hi = np.searchsorted(_E4M3_FINITE, a, side="left").clip(1, 126)
    lo = hi - 1
    pick_hi = (_E4M3_FINITE[hi] - a) < (a - _E4M3_FINITE[lo])
    code = np.where(pick_hi, hi, lo).astype(np.uint8)
    return code | ((x < 0).astype(np.uint8) << 7)


# Maps E4M3 codes back to float32
def fp8_decode(c):
    v = _E4M3[c & 0x7F]
    return np.where(c & 0x80, -v, v).astype(np.float32)


# Encoder, decoder and bits per value of each fixed format
FIXED = {
    "FP16": (fp16_encode, fp16_decode, 16),
    "BF16": (bf16_encode, bf16_decode, 16),
    "FP8": (fp8_encode, fp8_decode, 8),
}
