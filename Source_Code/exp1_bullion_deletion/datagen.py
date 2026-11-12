"""Generated training-style table for Experiment 1.

Bullion says training data is "categorized and sorted by user ID and timestamp" before it is
written, so rows here are sorted by user, then time. Rows per user are log-normal (a few heavy
users, many light ones). The paper publishes no data; every distribution here is our choice.
"""
import numpy as np


# Builds an 11-column table of n_rows rows sorted by user and time; returns (columns, schema, rows per user)
def make_table(n_rows, seed=0, mean_rows_per_user=50.0):
    rng = np.random.default_rng(seed)
    # Draws log-normal rows-per-user counts with the requested mean until they cover n_rows
    sigma = 1.0
    mu = np.log(mean_rows_per_user) - sigma ** 2 / 2
    counts = []
    total = 0
    while total < n_rows:
        c = np.maximum(1, rng.lognormal(mu, sigma, size=max(1000, n_rows // 20)).astype(np.int64))
        counts.append(c)
        total += int(c.sum())
    counts = np.concatenate(counts)
    cut = np.searchsorted(np.cumsum(counts), n_rows) + 1
    counts = counts[:cut]
    counts[-1] -= int(counts.sum()) - n_rows
    n_users = counts.size
    user_ids = np.sort(rng.choice(np.arange(1, 50 * n_users), size=n_users, replace=False)).astype(np.uint64)
    user = np.repeat(user_ids, counts)

    # Gives each user increasing timestamps (seconds) inside a 30-day window
    start = np.repeat(rng.integers(1_700_000_000, 1_700_000_000 + 86_400, size=n_users), counts)
    gaps = rng.integers(1, 2 * 2_592_000 // max(1, int(mean_rows_per_user)), size=n_rows)
    csum = np.cumsum(gaps)
    first = np.concatenate(([0], np.cumsum(counts)[:-1]))
    ts = (start + csum - np.repeat(csum[first] - gaps[first], counts)).astype(np.uint64)

    n_cat = 1000
    dictionary = np.array([b"<deleted>"] + [b"category_%05d" % i for i in range(1, n_cat + 1)], dtype="S16")
    # Dictionary codes run from 1 to n_cat; code 0 is reserved for the mask entry
    cat_codes = (1 + rng.zipf(1.3, size=n_rows) % n_cat).astype(np.uint64)
    device = (1 + rng.integers(0, 40, size=n_rows)).astype(np.uint64)
    device_dict = np.array([b"<deleted>"] + [b"device_%03d" % i for i in range(1, 41)], dtype="S16")

    # Adds one unique string per user (an account handle); its dictionary code is the user index + 1
    handle_dict = np.array([b"<deleted>"] + [b"user_%011d" % int(u) for u in user_ids], dtype="S16")
    handle_codes = np.repeat(np.arange(1, n_users + 1, dtype=np.uint64), counts)

    table = {
        "user_handle": handle_codes,
        "user_id": user,
        "event_time": ts,
        "item_id": rng.integers(1, 1 << 20, size=n_rows).astype(np.uint64),
        "ad_slot": rng.integers(1, 1 << 6, size=n_rows).astype(np.uint64),
        "category": cat_codes,
        "device": device,
        "click_count": rng.geometric(0.05, size=n_rows).astype(np.uint64),
        "watch_ms": (rng.exponential(30_000, size=n_rows) + 1).astype(np.uint64),
        "price_cents": (1000 + rng.integers(0, 50_000, size=n_rows)).astype(np.uint64),
        "region": np.repeat(rng.integers(1, 30, size=n_users), counts).astype(np.uint64),
    }
    schema = [
        {"name": "user_handle", "enc": "dict", "dictionary": handle_dict},
        {"name": "user_id", "enc": "rle"},
        {"name": "event_time", "enc": "for"},
        {"name": "item_id", "enc": "bitpack"},
        {"name": "ad_slot", "enc": "bitpack"},
        {"name": "category", "enc": "dict", "dictionary": dictionary},
        {"name": "device", "enc": "dict", "dictionary": device_dict},
        {"name": "click_count", "enc": "varint"},
        {"name": "watch_ms", "enc": "varint"},
        {"name": "price_cents", "enc": "for"},
        {"name": "region", "enc": "rle"},
    ]
    return table, schema, counts


# Picks about fraction * n_rows rows to delete: "scattered" draws rows uniformly, "by_user" takes
# whole users (contiguous rows), "one_range" takes a single contiguous block (the best case)
def pick_rows(n_rows, counts, fraction, pattern, rng):
    target = max(1, int(round(n_rows * fraction)))
    if pattern == "scattered":
        return np.sort(rng.choice(n_rows, size=target, replace=False))
    if pattern == "one_range":
        start = int(rng.integers(0, n_rows - target + 1))
        return np.arange(start, start + target)
    if pattern == "by_user":
        first = np.concatenate(([0], np.cumsum(counts)[:-1]))
        order = rng.permutation(counts.size)
        csum = np.cumsum(counts[order])
        k = int(np.searchsorted(csum, target)) + 1
        chosen = order[:k]
        rows = np.concatenate([np.arange(first[u], first[u] + counts[u]) for u in chosen])
        return np.sort(rows)
    raise ValueError(pattern)
