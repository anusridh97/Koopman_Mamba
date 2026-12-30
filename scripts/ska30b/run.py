"""Paired, one-example-at-a-time replay with the model's own weighted loss."""
from contextlib import nullcontext
from dataclasses import asdict
import json
import math

import torch

from experimentation.training.amp import amp_for
from koopman_lm.kernels.chol_stats import CholStats
from .hooks import CASES, ablation, capture
from .ops import probe_operators


def _jsonl(file, row):
    file.write(json.dumps(row, allow_nan=False) + "\n")
    file.flush()


def _check_guards(rows, stats):
    if not rows or any(r["blocks"] <= 0 for r in rows):
        raise RuntimeError("Expected guarded Cholesky in every active SKA layer")
    replay = CholStats(
        sum(r["fallback_blocks"] for r in rows), sum(r["blocks"] for r in rows),
        sum(r["fallback_blocks"] > 0 for r in rows), len(rows))
    if replay != stats:
        raise RuntimeError(f"Reconstructed guards {replay} disagree with forward {stats}")


def _forward(model, batch, device, index, chunks=0):
    example = {k: v[index:index+1].to(device) for k, v in batch.items()}
    ops = {}

    def inspect(layer, ska, x):
        ops[layer] = probe_operators(ska, x, sample_chunks=chunks,
                                     seed=42 + 1000 * index + layer)

    stats = CholStats()
    monitor = capture(model, inspect) if chunks else nullcontext([])
    amp, _ = amp_for(model.cfg, device.type, enabled=device.type == "cuda")
    with monitor as rows, stats.capture(), amp:
        loss = model(**example)["loss"].item()
    if not math.isfinite(loss):
        raise FloatingPointError(f"Nonfinite held-out loss at sequence {index}")
    if chunks:
        if [r["layer"] for r in rows] != list(model.cfg.ska_layer_indices):
            raise RuntimeError("Missing or reordered SKA measurements")
        for row in rows:
            row.update(ops[row["layer"]], sequence=index)
        _check_guards(rows, stats)
    return loss, stats, rows


@torch.no_grad()
def evaluate(model, batch, device, out, probes, chunks):
    n = len(batch["labels"])
    if not (1 <= probes <= n and chunks > 0):
        raise ValueError("Need 1 <= probes <= sequences and positive chunks")
    if model.training:
        raise ValueError("Evaluation requires eval()")
    weights = (batch["loss_weights"] * (batch["labels"] != -100)).double().sum(1).tolist()
    if not all(math.isfinite(w) and w >= 1 for w in weights):
        raise ValueError("Invalid per-sequence loss weights")
    losses, layers = {}, []
    # Spread probes across the same fixed shard slice scored in every condition.
    selected = set(torch.linspace(0, n-1, probes).round().long().tolist())
    with (out / "losses.jsonl").open("x") as scores, (out / "layers.jsonl").open("x") as traces:
        for case in CASES:
            losses[case] = []
            with ablation(model, case):
                for i in range(n):
                    sample = case == "baseline" and i in selected
                    loss, stats, rows = _forward(model, batch, device, i, chunks if sample else 0)
                    if case == "baseline" and i == 0:
                        first = stats
                    losses[case].append(loss)
                    _jsonl(scores, dict(case=case, sequence=i, loss=loss,
                                        weight=weights[i], **asdict(stats)))
                    for row in rows:
                        _jsonl(traces, row)
                        layers.append(row)
                    if i == 0 or (i+1) % 16 == 0 or i+1 == n:
                        print(f"{case} {i+1}/{n} loss={loss:.6f} {stats.summary()}", flush=True)
        # Check for leaked intervention state and instrumented vs uninstrumented drift.
        repeat, stats, _ = _forward(model, batch, device, 0)
        delta = repeat - losses["baseline"][0]
        _jsonl(scores, dict(case="baseline_replay", sequence=0, loss=repeat,
                            weight=weights[0], **asdict(stats)))
        if abs(delta) > 1e-5 or stats != first:
            raise RuntimeError(f"Uninstrumented baseline changed: delta={delta}, {first} vs {stats}")
    return losses, weights, layers, delta
