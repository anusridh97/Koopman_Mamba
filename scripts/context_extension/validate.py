"""Measure short-context perplexity on the historical held-out data, no optimizer."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from identities import REFERENCE, VAL
from plan import digest


WINDOW = 2048
TOTAL = 9276


def _range(start, stop, windows):
    if (
        any(type(n) is not int for n in (start, stop, windows))
        or not 0 <= start < stop <= windows <= TOTAL
    ):
        raise ValueError("invalid validation window range")


def _losses(values, count):
    if not isinstance(values, list) or len(values) != count:
        raise ValueError("wrong number of validation losses")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("invalid validation loss")


def _mean_loss(losses, count):
    # Match the historical loss += scalar loop, including on Python 3.12+
    # where sum() uses a compensated reduction for Python floats.
    loss = 0.0
    for value in losses:
        loss += value
    return loss / (count * WINDOW)


def _perplexity(nll):
    if not math.isfinite(nll):
        raise ValueError("invalid validation perplexity")
    try:
        return math.exp(nll)
    except OverflowError as exc:
        raise ValueError("invalid validation perplexity") from exc


def merge_validation(paths, windows):
    """Restore window order before summing. Never average per-worker perplexities."""
    _range(0, windows, windows)
    parts = {}
    for path in paths:
        shard = json.loads(Path(path).read_text())
        if not isinstance(shard, dict) or set(shard) != {"start", "stop", "losses"}:
            raise ValueError(f"invalid validation shard at {path}")
        start, stop = shard["start"], shard["stop"]
        _range(start, stop, windows)
        _losses(shard["losses"], stop - start)
        if start in parts:
            raise ValueError("duplicate validation range")
        parts[start] = shard["losses"]
    ordered = []
    for start in sorted(parts):
        if start != len(ordered):
            raise ValueError("overlapping or missing validation windows")
        ordered.extend(parts[start])
    if len(ordered) != windows:
        raise ValueError("incomplete validation")
    return _perplexity(_mean_loss(ordered, windows))


def _tokens(file):
    if digest(file) != VAL:
        raise ValueError("need the archived 19,000,089-token validation shard")
    t = np.memmap(file, mode="r", dtype="<u4")
    if len(t) != 19000089 or t.max() >= 128256:
        raise ValueError("unexpected validation shard")
    return t


def _score_groups(a, model, ids, count, batch, limit):
    """Yield loss scalars in order. Only the backbone may see extra windows."""
    import torch
    import torch.nn.functional as F
    from adapters import hidden

    stats = getattr(a, "eval_stats", None)
    if stats is None:
        stats = {}
    width = min(8, count, max(1, limit // WINDOW)) if limit else batch
    if limit:
        stats.update(
            validation_batch_requested=width,
            validation_batch_selected=width,
            validation_batch_rejected=0,
            validation_mismatch_count=0,
            validation_oom_count=0,
            validation_audit_tokens=0,
            validation_batched_tokens=0,
            validation_single_tokens=0,
        )

    def loss(h, y):
        # Preserve the original four 512-row projections and scalar additions
        # per window. In legacy CLI --batch mode this covers the entire group.
        return sum(
            F.cross_entropy(model.lm_head(u).float(), v, reduction="sum")
            for u, v in zip(h.split(512), y.split(512), strict=True)
        )

    def score(x, y, audit):
        h = hidden(model, a.kind, x)
        if not limit or len(x) == 1:
            return [loss(h.flatten(0, 1), y.flatten())]
        if audit:
            # Check all positions, including the last row in the first group.
            # Never accept a tolerance when a different GEMM changes a value.
            for j in range(len(x)):
                ref = hidden(model, a.kind, x[j : j + 1])
                stats["validation_audit_tokens"] += WINDOW
                if ref.dtype != h.dtype or not torch.equal(h[j : j + 1], ref):
                    return None
        return [loss(row, targets) for row, targets in zip(h, y, strict=True)]

    audit = bool(limit)
    i = 0
    while i < count:
        # Never use an unchecked batch shape or duplicate a validation window.
        size = 1 if limit and count - i < width else min(width, count - i)
        z = ids[i * WINDOW : (i + size) * WINDOW + 1]
        x, y = z[:-1].view(size, WINDOW), z[1:].view(size, WINDOW)
        try:
            values = score(x, y, audit)
        except torch.cuda.OutOfMemoryError:
            if not limit or size == 1:
                raise
            stats["validation_oom_count"] += 1
            stats["validation_batch_rejected"] = size
            width = size // 2
            stats["validation_batch_selected"] = width
            audit = True
        else:
            if values is None:
                # Retry the original windows on the scalar path.
                stats["validation_batch_rejected"] = size
                stats["validation_mismatch_count"] += 1
                stats["validation_audit_tokens"] += size * WINDOW
                width = stats["validation_batch_selected"] = 1
                continue
            if limit:
                key = "validation_single_tokens" if size == 1 else "validation_batched_tokens"
                stats[key] += size * WINDOW
            audit = False
            i += size
            yield values
            continue
        # The failed group's traceback has released its tensors by this point.
        if ids.is_cuda:
            torch.cuda.empty_cache()


def run(a, model=None):
    """Score [start, stop). A supplied model is already restored and configured for eval."""
    import torch
    from adapters import load, set_readout

    windows = getattr(a, "windows", None)
    windows = TOTAL if windows is None else windows
    batch = getattr(a, "batch", 1)
    limit = getattr(a, "eval_batch_tokens", 0)
    start = getattr(a, "start", 0)
    stop = getattr(a, "stop", None)
    stop = windows if stop is None else stop
    out = getattr(a, "out", None)
    _range(start, stop, windows)
    if type(batch) is not int or batch < 1 or (out is not None and batch != 1):
        raise ValueError("need a positive batch, exactly one for sharded validation")
    if type(limit) is not int or limit < 0 or (limit and batch != 1):
        raise ValueError("eval_batch_tokens requires a nonnegative integer and batch=1")
    t = _tokens(a.val / "train.bin")
    if model is None:
        model = load(a.kind, a.base).eval()
        set_readout(model, a.kind, a.readout)
        if a.weights:
            s = torch.load(a.weights, map_location="cpu", mmap=True, weights_only=True)
            if (s["signature"]["kind"], s["signature"]["readout"]) != (a.kind, a.readout):
                raise ValueError("model mismatch")
            model.load_state_dict(s["model"], strict=True)
            del s
    if model.training:
        raise ValueError("validation requires a model in eval mode")

    count = stop - start
    losses, pending = [], []
    with torch.no_grad():
        # One transfer per shard, including the final next-token target.
        ids = torch.tensor(
            t[WINDOW * start : WINDOW * stop + 1],
            device=next(model.parameters()).device,
            dtype=torch.long,
        )
        # Cache BF16 casts only while this model's weights stay fixed.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
            for values in _score_groups(a, model, ids, count, batch, limit):
                pending.extend(values)
                if len(pending) >= 256:
                    losses.extend(torch.stack(pending).cpu().tolist())
                    pending.clear()
            if pending:
                losses.extend(torch.stack(pending).cpu().tolist())
    _losses(losses, (count + batch - 1) // batch)
    nll = _mean_loss(losses, count)
    ppl = _perplexity(nll)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x") as f:
            json.dump(dict(start=start, stop=stop, losses=losses), f, allow_nan=False)
        return
    result = dict(
        kind=a.kind,
        weights=str(a.weights or a.base),
        readout=a.readout,
        windows=count,
        tokens=count * WINDOW,
        nll=nll,
        ppl=ppl,
        archive_ppl=REFERENCE[a.kind],
    )
    if limit and getattr(a, "eval_stats", None) is not None:
        result["eval_stats"] = a.eval_stats
    if count == TOTAL and not a.weights:
        result["relative_change_vs_archive"] = ppl / REFERENCE[a.kind] - 1
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", required=True, choices=list(REFERENCE))
    p.add_argument("--readout", type=int, choices=[0, 64], default=0)
    for name in ("base", "val", "weights"):
        p.add_argument("--" + name, type=Path, required=name != "weights")
    p.add_argument("--windows", type=int, help="Total number of validation windows")
    p.add_argument("--start", type=int, default=0, help="First window, inclusive")
    p.add_argument("--stop", type=int, help="Last window, exclusive")
    p.add_argument("--out", type=Path, help="Write per-window loss sums for a worker shard")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--eval-batch-tokens", type=int, default=0, help="Cap checked backbone batching")
    args = p.parse_args()
    args.eval_stats = {}
    run(args)
