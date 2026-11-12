"""MiniCol: a small columnar format for Experiment 1.

Our implementation of the deletion ideas in Section 2.1 of Bullion (Liao et al., CIDR 2025);
the authors' code is not public. Supports five page encodings (bit-packing, varint/LEB128, RLE,
dictionary, frame-of-reference), in-place deletion that rewrites only affected pages and never
grows a page past its slot, a one-bit-per-row deletion vector in the footer, and Merkle-style
checksums (page -> column chunk -> row group -> file).

Layout: [MAGIC 8 B][page slots ...][footer][footer length 8 B][MAGIC 8 B]

All I/O goes through CountingFile so the experiment can report exact bytes read and written.
"""
import hashlib
import io
import json
import os

import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import bitpack

MAGIC = b"MINICOL1"
RLE_DTYPE = np.dtype([("v", "<u8"), ("c", "<u4")])  # 12 bytes per run
HASH_BYTES = 8


# Hashes one page (or a list of child hashes) to 8 bytes with BLAKE2b
def page_hash(buf) -> bytes:
    return hashlib.blake2b(buf, digest_size=HASH_BYTES).digest()


# Wraps a file and counts the bytes of every positioned read and write
class CountingFile:
    def __init__(self, path, mode="r+b"):
        self.f = open(path, mode)
        self.bytes_read = 0
        self.bytes_written = 0

    # Reads size bytes at offset
    def pread(self, offset, size):
        self.f.seek(offset)
        b = self.f.read(size)
        self.bytes_read += len(b)
        return b

    # Writes data at offset
    def pwrite(self, offset, data):
        self.f.seek(offset)
        self.f.write(data)
        self.bytes_written += len(data)

    # Returns the file size in bytes
    def size(self):
        self.f.seek(0, os.SEEK_END)
        return self.f.tell()

    # Flushes, optionally fsyncs, and closes the file
    def close(self, sync=False):
        self.f.flush()
        if sync:
            os.fsync(self.f.fileno())
        self.f.close()


# Encodes uint64 values as LEB128 varints, one byte position per pass over all values
def varint_encode(values: np.ndarray) -> bytes:
    v = values.astype(np.uint64)
    nbytes = np.ones(v.size, dtype=np.int64)
    t = v >> np.uint64(7)
    while t.any():
        nbytes += (t > 0)
        t >>= np.uint64(7)
    total = int(nbytes.sum())
    out = np.zeros(total, dtype=np.uint8)
    starts = np.concatenate(([0], np.cumsum(nbytes)[:-1]))
    maxb = int(nbytes.max()) if v.size else 0
    for k in range(maxb):
        sel = nbytes > k
        byte = ((v[sel] >> np.uint64(7 * k)) & np.uint64(0x7F)).astype(np.uint8)
        cont = (nbytes[sel] > k + 1).astype(np.uint8) << 7
        out[starts[sel] + k] = byte | cont
    return out.tobytes()


# Returns (starts, ends) byte positions of each varint in a raw byte array
def varint_boundaries(raw: np.ndarray):
    ends = np.flatnonzero(raw < 0x80) + 1
    starts = np.concatenate(([0], ends[:-1]))
    return starts, ends


# Decodes a buffer of LEB128 varints back to uint64 values
def varint_decode(buf) -> np.ndarray:
    raw = np.frombuffer(buf, dtype=np.uint8)
    if raw.size == 0:
        return np.zeros(0, dtype=np.uint64)
    starts, ends = varint_boundaries(raw)
    lens = ends - starts
    out = np.zeros(starts.size, dtype=np.uint64)
    for k in range(int(lens.max())):
        sel = lens > k
        out[sel] |= (raw[starts[sel] + k].astype(np.uint64) & np.uint64(0x7F)) << np.uint64(7 * k)
    return out


# Encodes the values of one page with the column's encoding and returns the payload bytes
def encode_page(enc, values, col):
    if enc == "bitpack":
        return bitpack.pack(values, col["width"])
    if enc == "varint":
        return varint_encode(values)
    if enc == "rle":
        v = np.asarray(values, dtype=np.uint64)
        if v.size == 0:
            return b""
        change = np.flatnonzero(np.diff(v)) + 1
        starts = np.concatenate(([0], change))
        counts = np.diff(np.concatenate((starts, [v.size])))
        runs = np.zeros(starts.size, dtype=RLE_DTYPE)
        runs["v"] = v[starts]
        runs["c"] = counts
        return runs.tobytes()
    if enc == "dict":  # Values are dictionary codes; code 0 is the mask entry
        return bitpack.pack(values, col["width"])
    if enc == "for":
        v = np.asarray(values, dtype=np.uint64)
        base = int(v.min()) if v.size else 0
        return np.uint64(base).tobytes() + bitpack.pack(v - np.uint64(base), col["width"])
    raise ValueError(enc)


# Decodes the values physically stored in a page, deleted slots included
def decode_page(enc, buf, nvalues, col):
    if enc in ("bitpack", "dict"):
        return bitpack.unpack(buf, col["width"], nvalues)
    if enc == "varint":
        return varint_decode(buf)
    if enc == "rle":
        runs = np.frombuffer(buf, dtype=RLE_DTYPE)
        return np.repeat(runs["v"], runs["c"])
    if enc == "for":
        base = np.frombuffer(buf, dtype=np.uint64, count=1)[0]
        return bitpack.unpack(memoryview(buf)[8:], col["width"], nvalues) + base
    raise ValueError(enc)


# Serialises the footer: a length-prefixed JSON header followed by an .npz of the arrays
def _pack_footer(meta, arrays):
    bio = io.BytesIO()
    np.savez(bio, **arrays)
    blob = bio.getvalue()
    head = json.dumps(meta).encode()
    return np.uint32(len(head)).tobytes() + head + blob


# Parses a footer written by _pack_footer
def _unpack_footer(buf):
    hlen = int(np.frombuffer(buf, dtype=np.uint32, count=1)[0])
    meta = json.loads(buf[4:4 + hlen].decode())
    arrays = dict(np.load(io.BytesIO(buf[4 + hlen:]), allow_pickle=False))
    return meta, arrays


# Recomputes chunk, row-group and root hashes from the page hashes, for all chunks or only the given ones
def _merkle(arrays, meta, only_chunks=None):
    ph = arrays["page_hash"]
    n_rg, n_col = meta["n_row_groups"], len(meta["columns"])
    chunk_hash = arrays["chunk_hash"]
    cs = arrays["chunk_page_start"]
    chunks = range(n_rg * n_col) if only_chunks is None else sorted(only_chunks)
    for ch in chunks:
        chunk_hash[ch] = np.frombuffer(page_hash(ph[cs[ch]:cs[ch + 1]].tobytes()), dtype=np.uint8)
    rgs = range(n_rg) if only_chunks is None else sorted({ch // n_col for ch in chunks})
    for rg in rgs:
        arrays["rg_hash"][rg] = np.frombuffer(
            page_hash(chunk_hash[rg * n_col:(rg + 1) * n_col].tobytes()), dtype=np.uint8)
    arrays["root_hash"][:] = np.frombuffer(page_hash(arrays["rg_hash"].tobytes()), dtype=np.uint8)


# Writes a table (column name -> uint64 array, dictionary codes for dict columns) and returns bytes written.
# Each schema entry is {name, enc, [dictionary]}; rows per page are chosen to hit target_page_bytes.
def write_table(path, table, schema, target_page_bytes=64 * 1024, rows_per_group=250_000):
    n_rows = len(next(iter(table.values())))
    n_rg = (n_rows + rows_per_group - 1) // rows_per_group
    # Estimates bits per value for each column to size its pages
    cols = []
    for s in schema:
        c = {"name": s["name"], "enc": s["enc"]}
        v = table[s["name"]]
        if s["enc"] in ("bitpack", "dict"):
            c["width"] = bitpack.bits_needed(int(v.max()))
            bits = c["width"]
        elif s["enc"] == "for":
            # The width must fit the largest (max - min) of any row group, which bounds every page
            spans = [int(v[g * rows_per_group:(g + 1) * rows_per_group].max()) -
                     int(v[g * rows_per_group:(g + 1) * rows_per_group].min()) for g in range(n_rg)]
            c["width"] = bitpack.bits_needed(max(spans))
            bits = c["width"]
        elif s["enc"] == "varint":
            sample = v[: min(n_rows, 100_000)]
            bits = 8.0 * len(varint_encode(sample)) / max(1, sample.size)
        elif s["enc"] == "rle":
            sample = v[: min(n_rows, 200_000)]
            n_runs = 1 + int(np.count_nonzero(np.diff(sample)))
            bits = 8.0 * RLE_DTYPE.itemsize * n_runs / max(1, sample.size)
        c["rows_per_page"] = int(max(1, (target_page_bytes * 8) // max(bits, 1e-9)))
        cols.append(c)

    # Writes the pages row group by row group, column by column
    page_off, page_slot, page_used, page_rows, page_hashes = [], [], [], [], []
    chunk_page_start = [0]
    f = CountingFile(path, "w+b")
    f.pwrite(0, MAGIC)
    pos = len(MAGIC)
    for rg in range(n_rg):
        lo, hi = rg * rows_per_group, min(n_rows, (rg + 1) * rows_per_group)
        for c in cols:
            v = table[c["name"]]
            for p0 in range(lo, hi, c["rows_per_page"]):
                p1 = min(hi, p0 + c["rows_per_page"])
                payload = encode_page(c["enc"], v[p0:p1], c)
                f.pwrite(pos, payload)
                page_off.append(pos)
                page_slot.append(len(payload))
                page_used.append(len(payload))
                page_rows.append(p1 - p0)
                page_hashes.append(np.frombuffer(page_hash(payload), dtype=np.uint8))
                pos += len(payload)
            chunk_page_start.append(len(page_off))

    # Builds the footer: page table, Merkle hashes, an empty deletion vector and the dictionaries
    meta = {"n_rows": n_rows, "rows_per_group": rows_per_group, "n_row_groups": n_rg,
            "columns": cols, "target_page_bytes": target_page_bytes}
    arrays = {
        "page_off": np.array(page_off, dtype=np.uint64),
        "page_slot": np.array(page_slot, dtype=np.uint32),  # Bytes reserved for the page
        "page_used": np.array(page_used, dtype=np.uint32),  # Bytes currently in use
        "page_rows": np.array(page_rows, dtype=np.uint32),  # Values physically stored
        "page_hash": np.array(page_hashes, dtype=np.uint8).reshape(-1, HASH_BYTES),
        "chunk_page_start": np.array(chunk_page_start, dtype=np.uint32),
        "chunk_hash": np.zeros((n_rg * len(cols), HASH_BYTES), dtype=np.uint8),
        "rg_hash": np.zeros((n_rg, HASH_BYTES), dtype=np.uint8),
        "root_hash": np.zeros(HASH_BYTES, dtype=np.uint8),
        "deletion_vector": np.zeros((n_rows + 7) // 8, dtype=np.uint8),
    }
    for s in schema:
        if s["enc"] == "dict":
            arrays["dict_" + s["name"]] = s["dictionary"]
    _merkle(arrays, meta)
    footer = _pack_footer(meta, arrays)
    f.pwrite(pos, footer + np.uint64(len(footer)).tobytes() + MAGIC)
    written = f.bytes_written
    f.close()
    return written


# Reads the footer from the end of the file; returns (meta, arrays, footer offset, footer length)
def read_footer(f: CountingFile):
    size = f.size()
    tail = f.pread(size - 16, 16)
    assert tail[8:] == MAGIC, "not a MiniCol file"
    flen = int(np.frombuffer(tail[:8], dtype=np.uint64)[0])
    foot_off = size - 16 - flen
    meta, arrays = _unpack_footer(f.pread(foot_off, flen))
    return meta, arrays, foot_off, flen


# Expands the packed deletion vector into a boolean mask over all rows
def _dv_bits(arrays, n_rows):
    return np.unpackbits(arrays["deletion_vector"], bitorder="little", count=n_rows).astype(bool)


# Reads every page and returns (live rows per column, deleted mask, I/O stats, meta, arrays).
# physical=True keeps deleted slots, so tests can check that deleted values are really overwritten.
def read_table(path, physical=False):
    f = CountingFile(path, "rb")
    meta, arrays, _, _ = read_footer(f)
    n_rows, rpg = meta["n_rows"], meta["rows_per_group"]
    deleted = _dv_bits(arrays, n_rows)
    out = {}
    n_col = len(meta["columns"])
    for ci, c in enumerate(meta["columns"]):
        parts = []
        for rg in range(meta["n_row_groups"]):
            ch = rg * n_col + ci
            lo = rg * rpg
            for k, pg in enumerate(range(arrays["chunk_page_start"][ch], arrays["chunk_page_start"][ch + 1])):
                buf = f.pread(int(arrays["page_off"][pg]), int(arrays["page_used"][pg]))
                vals = decode_page(c["enc"], buf, int(arrays["page_rows"][pg]), c)
                p0 = lo + k * c["rows_per_page"]
                p1 = min(n_rows, lo + rpg, p0 + c["rows_per_page"])
                if c["enc"] == "rle":
                    # RLE pages hold only live values, so there is nothing to drop
                    parts.append(vals)
                elif physical:
                    parts.append(vals)
                else:
                    parts.append(vals[~deleted[p0:p1]])
        out[c["name"]] = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint64)
    stats = {"bytes_read": f.bytes_read}
    f.close()
    return out, deleted, stats, meta, arrays


# Rehashes every page from disk and compares the whole Merkle tree with the footer; returns (ok, bytes hashed)
def verify_checksums(path):
    f = CountingFile(path, "rb")
    meta, arrays, _, _ = read_footer(f)
    fresh = {k: v.copy() for k, v in arrays.items()}
    hashed = 0
    for pg in range(arrays["page_off"].size):
        buf = f.pread(int(arrays["page_off"][pg]), int(arrays["page_slot"][pg]))
        hashed += len(buf)
        fresh["page_hash"][pg] = np.frombuffer(page_hash(buf), dtype=np.uint8)
    _merkle(fresh, meta)
    f.close()
    ok = all(np.array_equal(fresh[k], arrays[k]) for k in ("page_hash", "chunk_hash", "rg_hash", "root_hash"))
    return ok, hashed


# Physically deletes the given global row ids by rewriting only the pages that hold them (Bullion's idea).
# Overwrites each page in its own slot, updates the deletion vector and the touched hashes, and returns I/O stats.
def delete_in_place(path, rows, sync=False):
    rows = np.unique(np.asarray(rows, dtype=np.int64))
    f = CountingFile(path, "r+b")
    meta, arrays, foot_off, flen = read_footer(f)
    footer_bytes_read = f.bytes_read
    n_rows, rpg, n_col = meta["n_rows"], meta["rows_per_group"], len(meta["columns"])
    deleted_before = _dv_bits(arrays, n_rows)
    # Skips rows that an earlier call already deleted
    rows = rows[~deleted_before[rows]]
    deleted_after = deleted_before.copy()
    deleted_after[rows] = True

    pages_touched = 0
    data_bytes_written = 0
    bytes_hashed = 0
    touched_chunks = set()
    rg_of = rows // rpg
    # Groups the deleted rows by (row group, page) for each column and rewrites each touched page once
    for ci, c in enumerate(meta["columns"]):
        rpp = c["rows_per_page"]
        local_page = (rows - rg_of * rpg) // rpp
        key = rg_of * (1 << 32) + local_page
        uniq, first = np.unique(key, return_index=True)
        bounds = np.concatenate((first, [rows.size]))
        for u, a, b in zip(uniq, bounds[:-1], bounds[1:]):
            rg, lp = int(u >> 32), int(u & 0xFFFFFFFF)
            ch = rg * n_col + ci
            pg = int(arrays["chunk_page_start"][ch]) + lp
            p0 = rg * rpg + lp * rpp
            off, slot = int(arrays["page_off"][pg]), int(arrays["page_slot"][pg])
            used = int(arrays["page_used"][pg])
            buf = bytearray(f.pread(off, slot))
            local = rows[a:b] - p0  # Positions inside the page
            enc = c["enc"]
            if enc in ("bitpack", "dict"):
                vals = bitpack.unpack(buf, c["width"], int(arrays["page_rows"][pg]))
                vals[local] = 0  # 0 is the mask value, or the mask entry of the dictionary
                new = bitpack.pack(vals, c["width"])
            elif enc == "varint":
                raw = np.frombuffer(bytes(buf[:used]), dtype=np.uint8).copy()
                starts, ends = varint_boundaries(raw)
                for s, e in zip(starts[local], ends[local]):
                    # Clears the 7 data bits and keeps the continuation bits, so the length is unchanged
                    raw[s:e] &= 0x80
                new = raw.tobytes()
            elif enc == "for":
                nvals = int(arrays["page_rows"][pg])
                base = int(np.frombuffer(bytes(buf[:8]), dtype=np.uint64)[0])
                vals = bitpack.unpack(memoryview(bytes(buf))[8:], c["width"], nvals) + np.uint64(base)
                p1 = min(n_rows, rg * rpg + rpg, p0 + rpp)
                live = ~deleted_after[p0:p1]
                # Re-bases on the live values so a deleted minimum does not survive in the page
                # header, and sets deleted slots to the new base
                new_base = int(vals[live].min()) if live.any() else 0
                vals[~live] = new_base
                new = np.uint64(new_base).tobytes() + bitpack.pack(vals - np.uint64(new_base), c["width"])
            elif enc == "rle":
                # Maps row positions to positions among the live values, since RLE pages store only those
                p1 = min(n_rows, rg * rpg + rpg, p0 + rpp)
                was_live = ~deleted_before[p0:p1]
                live_pos = np.cumsum(was_live) - 1
                vals = decode_page("rle", bytes(buf[:used]), None, c)
                keep = np.ones(vals.size, dtype=bool)
                keep[live_pos[local]] = False
                new = encode_page("rle", vals[keep], c)
                arrays["page_rows"][pg] = int(keep.sum())
            else:
                raise ValueError(enc)
            # Enforces the paper's key rule: a page must never grow
            if len(new) > slot:
                raise AssertionError("page grew after deletion: %s %d > %d" % (enc, len(new), slot))
            arrays["page_used"][pg] = len(new)
            # Pads the page so the slot keeps its size
            new = new + b"\x00" * (slot - len(new))
            f.pwrite(off, new)
            data_bytes_written += slot
            bytes_hashed += slot
            arrays["page_hash"][pg] = np.frombuffer(page_hash(new), dtype=np.uint8)
            touched_chunks.add(ch)
            pages_touched += 1

    # Rewrites the footer in place; it has a fixed size, so nothing after it moves
    arrays["deletion_vector"] = np.packbits(deleted_after, bitorder="little")
    _merkle(arrays, meta, only_chunks=touched_chunks)
    footer = _pack_footer(meta, arrays)
    assert len(footer) == flen, "footer size must not change"
    f.pwrite(foot_off, footer)
    stats = {
        "rows_deleted": int(rows.size),
        "pages_touched": pages_touched,
        "pages_total": int(arrays["page_off"].size),
        "data_bytes_written": data_bytes_written,
        "footer_bytes_written": len(footer),
        "bytes_written": f.bytes_written,
        "bytes_read": f.bytes_read,
        "footer_bytes_read": footer_bytes_read,
        "bytes_hashed_incremental": bytes_hashed,
        "file_bytes": foot_off + flen + 16,
        "data_bytes_total": int(arrays["page_slot"].sum()),
    }
    f.close(sync=sync)
    return stats
