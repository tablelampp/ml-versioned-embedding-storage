"""Correctness tests for MiniCol. Run: python3 test_minicol.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import minicol as mc
from datagen import make_table


# Round-trips a generated table, deletes two batches in place, and checks rows, checksums and erased values
def check(n_rows=60_000, page_bytes=4096, seed=1):
    rng = np.random.default_rng(seed)
    table, schema, _ = make_table(n_rows, seed=seed)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.minicol")
        mc.write_table(path, table, schema, target_page_bytes=page_bytes, rows_per_group=25_000)
        got, deleted, _, meta, _ = mc.read_table(path)
        for k in table:
            assert np.array_equal(got[k], table[k]), "round trip failed for " + k
        ok, _ = mc.verify_checksums(path)
        assert ok

        # Runs two delete batches so the live-position mapping of RLE pages is exercised
        all_deleted = np.zeros(n_rows, dtype=bool)
        for _ in range(2):
            rows = rng.choice(n_rows, size=n_rows // 40, replace=False)
            stats = mc.delete_in_place(path, rows)
            all_deleted[rows] = True
            got, deleted, _, meta, arrays = mc.read_table(path)
            assert np.array_equal(deleted, all_deleted)
            for k in table:
                assert np.array_equal(got[k], table[k][~all_deleted]), "wrong live rows in " + k
            ok, _ = mc.verify_checksums(path)
            assert ok, "checksum mismatch after in-place delete"
            assert stats["bytes_written"] == stats["data_bytes_written"] + stats["footer_bytes_written"]

        # Checks that deleted values are physically gone from the fixed-slot encodings
        phys, _, _, meta, arrays = mc.read_table(path, physical=True)
        for c in meta["columns"]:
            name, enc = c["name"], c["enc"]
            if enc in ("bitpack", "varint", "dict"):
                assert (phys[name][all_deleted] == 0).all(), "deleted values still present in " + name
            if enc == "rle":
                assert phys[name].size == (~all_deleted).sum()
    return True


if __name__ == "__main__":
    for pb in (1024, 4096, 65536):
        for seed in (1, 2):
            assert check(page_bytes=pb, seed=seed)
    print("all MiniCol tests passed")
