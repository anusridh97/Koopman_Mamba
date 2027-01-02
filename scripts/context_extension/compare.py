"""Document-pair bootstrap for A, A-B or (A-B)-(C-D), positive favors A except NLL."""

import argparse
import json
from pathlib import Path
import numpy as np

METRICS = ("nll", "short_gain", "half_gain", "swap_gain", "acc8", "both", "top1", "margin")
SAME = ("signature", "split", "seed", "records", "cue", "tokenizer_hash", "script", "adapter")


def read(path):
    head, *body = [json.loads(t) for t in Path(path).read_text().splitlines()]
    if not body or body.pop() != {"complete": True}:
        raise ValueError("incomplete evaluation")
    expected = [(n, j) for j in range(head["pairs"] * 2) for n in head["lengths"]]
    if [(r["length"], r["doc"]) for r in body] != expected:
        raise ValueError("missing, duplicate or shuffled rows")
    if any(r["pair"] != r["doc"] // 2 for r in body):
        raise ValueError("invalid matched clusters")
    return head, body


def report(paths, draws=5000, seed=987):
    weights = {1: [1], 2: [1, -1], 4: [1, -1, -1, 1]}.get(len(paths))
    if not weights:
        raise ValueError("supply 1, 2 or 4 files")
    runs = [read(p) for p in paths]
    h, r = runs[0]
    pairs = h["pairs"]
    if pairs < 2:
        raise ValueError("need >=2 pairs")
    for hd, rows in runs[1:]:
        if (
            hd["lengths"] != h["lengths"]
            or hd["pairs"] != pairs
            or any(hd["meta"][k] != h["meta"][k] for k in SAME)
        ):
            raise ValueError("unmatched evaluations")
        if any((u["depth"], u["lag"]) != (v["depth"], v["lag"]) for u, v in zip(r, rows)):
            raise ValueError("unmatched probes")
    values = sum(
        w * np.array([[row[k] for k in METRICS] for row in rows])
        for w, (_, rows) in zip(weights, runs)
    )
    if not np.isfinite(values).all():
        raise ValueError("nonfinite result")
    rng = np.random.default_rng(seed)
    indices = rng.integers(pairs, size=(draws, pairs))
    result = dict(
        contrast=weights,
        files=list(map(str, paths)),
        clusters=pairs,
        columns=["mean", "low95", "high95"],
        by_length={},
    )
    # Resample the same document pairs for every contrast and length.
    for n in h["lengths"]:
        use = np.array([row["length"] == n for row in r])
        grouped = values[use].reshape(pairs, 2, len(METRICS)).mean(1)
        boot = np.concatenate(
            [grouped[i].mean(1) for i in np.array_split(indices, 20) if len(i)], axis=0
        )
        stats = np.vstack((grouped.mean(0), np.quantile(boot, [0.025, 0.975], axis=0)))
        row = {k: list(map(float, m)) for k, m in zip(METRICS, stats.T)}
        for d in sorted({x["depth"] for x in r}):
            select = use & np.array([x["depth"] == d for x in r])
            row[f"acc8_at_{d}"] = float(values[select, METRICS.index("acc8")].mean())
        result["by_length"][n] = row
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", nargs="+")
    print(json.dumps(report(p.parse_args().results), indent=2))
