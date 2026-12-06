"""Vectorised bit-packing on NumPy arrays, little-endian bit order."""
import numpy as np


# Returns the smallest bit width (at least 1) that holds every value in [0, max_value]
def bits_needed(max_value: int) -> int:
    return max(1, int(max_value).bit_length())


# Packs non-negative integers into `width` bits each and returns the byte buffer
def pack(values: np.ndarray, width: int) -> bytes:
    v = np.ascontiguousarray(values, dtype=np.uint64)
    if v.size == 0:
        return b""
    shifts = np.arange(width, dtype=np.uint64)
    bits = ((v[:, None] >> shifts) & np.uint64(1)).astype(np.uint8)
    return np.packbits(bits.reshape(-1), bitorder="little").tobytes()


# Unpacks `count` values of `width` bits each from a buffer written by pack()
def unpack(buf, width: int, count: int) -> np.ndarray:
    if count == 0:
        return np.zeros(0, dtype=np.uint64)
    raw = np.frombuffer(buf, dtype=np.uint8, count=(count * width + 7) // 8)
    bits = np.unpackbits(raw, bitorder="little", count=count * width).reshape(count, width)
    weights = np.uint64(1) << np.arange(width, dtype=np.uint64)
    return (bits.astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64)


# Returns the byte size of `count` values packed at `width` bits each
def packed_size(count: int, width: int) -> int:
    return (count * width + 7) // 8
