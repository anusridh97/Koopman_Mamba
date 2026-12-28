"""Record or compare two full updates of the matched synthetic probe.

Run a copy of this file outside both checkouts, with PYTHONPATH=$PWD in
each checkout. Use a new --out directory for each invocation and pass the
first directory as --reference to the second. For DDP use torchrun on one
node with eight processes and the same flags for both invocations.
"""
import argparse
import hashlib
import json
import os
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from experimentation.training.repro import enable_determinism
from koopman_lm.kernels import chol_block
from koopman_lm.kernels.chol_stats import CholStats
from scripts import probe_pdbs as probe


def fingerprint(t):
    t = t.detach().contiguous()
    if not torch.isfinite(t).all().item():
        raise FloatingPointError("nonfinite tensor")
    data = t.cpu().reshape(-1).view(torch.uint8).numpy()
    return [str(t.dtype), list(t.shape), hashlib.sha256(data).hexdigest()]


def check(args, rank, world, device):
    filename = f"rank{rank}.json"
    expected = json.loads((args.reference / filename).read_text()) if args.reference else None
    actual = {}
    stats = CholStats()

    def record(key, value):
        if key in actual:
            raise ValueError(key)
        if isinstance(value, torch.Tensor):
            try:
                value = fingerprint(value)
            except FloatingPointError as error:
                raise FloatingPointError(f"rank {rank} {key} {stats.summary()}") from error
        actual[key] = value
        if expected is not None and expected.get(key) != value:
            raise AssertionError(f"rank {rank} {key} {expected.get(key)} != {value} {stats.summary()}")

    ska = args.model == "ska"
    r, s = (64, 8) if ska else (0, 0)
    record("setup", [args.model, args.batch, r, s, world, rank, args.no_sync,
                     args.gradient_as_bucket_view, 42 + rank])
    print("checkout", probe.__file__, actual["setup"], flush=True)
    opts = probe._parse_args([
        "--model-from-run", "configs/runs/peer/ska-1p5b-matched.yaml",
        "--seq", "2048", "--pdbs", str(args.batch), "--effective-batch", str(32 * world),
        "--deterministic", "--readout-block-size", str(r), "--chol-block-size", str(s),
    ], world)
    cfg = probe._model_config(opts)
    if not ska:
        cfg = replace(cfg, ska_layer_indices=())
    torch.manual_seed(42 + rank)
    task = probe.ShardTask()
    raw = task.build_model(cfg).to(device)
    params = dict(raw.named_parameters())
    assert sum(p.numel() for p in params.values()) == (1501551805 if ska else 1452562925)
    assert cfg.compute_precision == "bf16"
    model = raw
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            raw, device_ids=[device.index], gradient_as_bucket_view=args.gradient_as_bucket_view)
    opt = torch.optim.AdamW(probe.param_groups(raw, 0.1), lr=1e-5, betas=(0.9, 0.95),
                            weight_decay=0.1, fused=True)
    amp, _ = probe.amp_for(cfg, "cuda", enabled=True)
    batches = probe._shard_batches(args.batch, 32 // args.batch, 2048, cfg.vocab_size,
                                    rank, world, device)
    record("initial_states", len(opt.state))
    for name, p in params.items():
        record("init/" + name, p)
    for i, batch in enumerate(batches):
        for k, t in batch.items():
            record(f"batch{i}/{k}", t)

    # Observe the actual mask at its existing host read, including which
    # blocks route to the repair path. Do not change the guards or counters.
    boundary = chol_block._boundary
    routes = []

    def traced_boundary(*a, **kw):
        *values, read = boundary(*a, **kw)
        if not kw.get("stage_mask"):
            return (*values, read)

        def traced_read():
            mask = read()
            routes.append(fingerprint(mask))
            return mask
        return (*values, traced_read)

    for step in range(2):
        prefix = f"step{step}/"
        for micro, batch in enumerate(batches):
            routes.clear()
            stats = CholStats()
            local = args.no_sync and micro + 1 < len(batches)
            with model.no_sync() if local else nullcontext():
                with patch.object(chol_block, "_boundary", traced_boundary), stats.capture(), amp:
                    raw_loss = task.step_loss(model, batch)
                    loss = raw_loss / len(batches)
                print(rank, step, micro, raw_loss.item(), stats.summary(), flush=True)
                assert len(routes) == stats.total_calls == (10 if ska else 0)
                record(prefix + f"routes{micro}", list(routes))
                record(prefix + f"fallback{micro}", stats.metrics())
                record(prefix + f"raw{micro}", raw_loss)
                record(prefix + f"loss{micro}", loss)
                loss.backward()
                del raw_loss, loss
        for name, p in params.items():
            if p.grad is None:
                raise AssertionError(f"missing gradient {name}")
            record(prefix + "grad/" + name, p.grad)
        record(prefix + "norm", torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        for name, p in params.items():
            record(prefix + "param/" + name, p)
            assert {"exp_avg", "exp_avg_sq", "step"} <= opt.state[p].keys()
            for k, t in opt.state[p].items():
                record(prefix + k + "/" + name, t)
        opt.zero_grad(set_to_none=True)
    if expected is not None and actual != expected:
        raise AssertionError(expected.keys() - actual.keys())
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / filename).open("x") as f:
        json.dump(actual, f, sort_keys=True)
    print("PASS" if expected is not None else "REFERENCE", rank, len(actual), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ska", "mamba"), required=True)
    parser.add_argument("--batch", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--no-sync", action="store_true")
    parser.add_argument("--gradient-as-bucket-view", action="store_true")
    args = parser.parse_args()
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world not in (1, 8) or world != torch.cuda.device_count():
        parser.error("match one or eight visible devices to world size")
    if world == 1 and (args.no_sync or args.gradient_as_bucket_view):
        parser.error("DDP flags require torchrun")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    enable_determinism(warn_only=True)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        check(args, dist.get_rank() if world > 1 else 0, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
