"""Deterministic matched probes shared by both accelerator backends."""

import numpy as np


def probes(tokens, encode, seed, records=8, depth=0.25, cue=False):
    """Insert records in the far half. Exchange two codes, keep the suffix identical."""
    n = len(tokens)
    if records < 8 or records > 64 or not 0.02 <= depth <= 0.46:
        raise ValueError("check record count and depth")
    rng = np.random.default_rng(seed)
    keys = rng.choice(900, size=records, replace=False) + 100
    values = rng.choice(900, size=records, replace=False) + 100
    codes = [encode(str(v)) for v in values]
    if any(len(ids) != 1 for ids in codes) or len({a[0] for a in codes}) != records:
        raise ValueError("need distinct one-token three-digit labels")

    def prefix(k):
        return f"\nThe code for account K{k} is "

    query = encode(prefix(keys[0]))
    if any(
        encode(prefix(k) + str(v)) != encode(prefix(k)) + c for k, v, c in zip(keys, values, codes)
    ):
        raise ValueError("tokenizer is not prefix stable for this template")
    x = np.array(tokens, copy=True)
    x[-len(query) :] = query
    if cue:
        start = encode(f"\nFind the code for account K{keys[0]}.\n")
        x[: len(start)] = start
    starts = [int(n * depth)]
    # Put all alternatives in the far half too. Leave space around the target.
    size = max(len(encode(prefix(k))) + 3 for k in keys)
    if starts[0] < size or starts[0] + size > n // 2 or (cue and len(start) > starts[0]):
        raise ValueError("target too close to edge")
    free = [t for t in range(size, n // 2 - size, size) if abs(t - starts[0]) >= size]
    if len(free) < records - 1:
        raise ValueError("too many records for this length")
    starts += list(rng.choice(free, size=records - 1, replace=False))
    positions = []
    for k, c, i in zip(keys, codes, starts):
        p = encode(prefix(k))
        row = p + c + encode(".\n")
        if len(row) > size:
            raise ValueError("template length")
        x[i : i + len(row)] = row
        positions.append(i + len(p))
    y = x.copy()
    a, b = positions[:2]
    y[a], y[b] = x[b], x[a]
    return x, y, [a[0] for a in codes[:8]], n - int(a)
