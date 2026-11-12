"""Sliding-window delta encoding for list<int64> feature columns.

Our implementation of the encoding sketched in Section 2.2 and Figure 4 of Bullion. Each row is
a list of ids (e.g. the last 256 ads a user clicked). A row that shares a contiguous block with
the previous row is stored as

    <flag = 1> <start, end of the shared block in the previous row>
    <new ids at the head> <new ids at the tail>

plus the new ids; any other row is stored in full (flag = 0) and becomes the new base. Small
numbers go to a varint "metadata" stream and ids to an int64 "data" stream, as in Figure 4.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exp1_bullion_deletion.minicol import varint_decode, varint_encode


# Finds the longest block prev[a:a+n] == cur[h:h+n] and returns (a, h, n). Tries only the alignments
# where prev[0] occurs in cur (new ids at the head) or cur[0] occurs in prev (new ids at the tail).
def _best_overlap(prev, cur):
    best = (0, 0, 0)
    # Window slid forward: cur = head + prev[0:n] + tail
    for h in np.flatnonzero(cur == prev[0])[:4]:
        n = min(prev.size, cur.size - h)
        eq = prev[:n] == cur[h:h + n]
        n_ok = n if eq.all() else int(np.argmin(eq))
        if n_ok > best[2]:
            best = (0, int(h), n_ok)
    # Window slid the other way: cur = prev[a:a+n] + tail
    for a in np.flatnonzero(prev == cur[0])[:4]:
        n = min(prev.size - a, cur.size)
        eq = prev[a:a + n] == cur[:n]
        n_ok = n if eq.all() else int(np.argmin(eq))
        if n_ok > best[2]:
            best = (int(a), 0, n_ok)
    return best


# Encodes a list of 1-D int64 rows; returns (metadata bytes, data bytes, stats)
def encode(rows, min_overlap=4):
    meta, data = [], []
    prev = None
    n_delta = 0
    for cur in rows:
        a = h = n = 0
        if prev is not None and prev.size and cur.size:
            a, h, n = _best_overlap(prev, cur)
        if n >= min_overlap:
            tail = cur[h + n:]
            meta.extend((1, a, a + n - 1, h, tail.size))
            if h:
                data.append(cur[:h])
            if tail.size:
                data.append(tail)
            n_delta += 1
        else:
            meta.extend((0, cur.size))
            data.append(cur)
        prev = cur
    meta_bytes = varint_encode(np.array(meta, dtype=np.uint64))
    data_bytes = np.concatenate(data).astype("<i8").tobytes() if data else b""
    return meta_bytes, data_bytes, {"rows": len(rows), "delta_rows": n_delta}


# Rebuilds the rows from the two streams written by encode()
def decode(meta_bytes, data_bytes):
    meta = varint_decode(meta_bytes).astype(np.int64)
    data = np.frombuffer(data_bytes, dtype="<i8")
    rows, prev = [], None
    i = d = 0
    while i < meta.size:
        if meta[i] == 0:
            n = meta[i + 1]
            cur = data[d:d + n]
            d += n
            i += 2
        else:
            a, b, h, t = meta[i + 1:i + 5]
            cur = np.concatenate((data[d:d + h], prev[a:b + 1], data[d + h:d + h + t]))
            d += h + t
            i += 5
        rows.append(cur)
        prev = cur
    return rows
