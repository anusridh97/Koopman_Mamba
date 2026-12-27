"""Distributed numerical comparison of the matched SKA training block."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experimentation.run.resolve import resolve_run_spec
from experimentation.training.repro import enable_determinism
from koopman_lm.kernels import chol_block, inverse_cholesky
from koopman_lm.kernels.chol_stats import CholStats
from koopman_lm.modules.seq.ska_block import SKABlock
from scripts.check_chol_bitwise import baseline, identical


def _snapshots(model, inv, batches):
    """Save the first local gradients before DDP overwrites them in the second backward."""
    snapshots = {}
    stats = CholStats()
    with patch.object(inverse_cholesky, "ska_exact_inverse_cholesky", inv.ska_exact_inverse_cholesky):
        for i, (data, dy) in enumerate(batches):
            h = data.detach().requires_grad_()
            with model.no_sync() if i == 0 else nullcontext():
                with stats.capture(), torch.autocast("cuda", dtype=torch.bfloat16):
                    y = model(h)
                y.backward(dy / len(batches))
            label = f"micro {i + 1}"
            snapshots[f"{label} output"] = y.detach()
            snapshots[f"{label} dInput"] = h.grad
            for name, p in model.named_parameters():
                snapshots[f"{label} grad {name}"] = None if p.grad is None else p.grad.detach().clone()
    return stats, snapshots


def _bitwise(cfg, rank):
    cfg = replace(cfg, ska_chol_block_size=8, ska_readout_block_size=64)
    torch.manual_seed(17)
    ref, fast = SKABlock(cfg).cuda(), SKABlock(cfg).cuda()
    fast.load_state_dict(ref.state_dict(), strict=True)
    ref, fast = (DDP(m, device_ids=[rank], gradient_as_bucket_view=True) for m in (ref, fast))
    torch.manual_seed(71 + dist.get_rank())
    batches = [torch.randn(2, 2048, cfg.d_model, device="cuda") for _ in range(2)]
    batches = [(x, torch.randn_like(x)) for x in batches]
    with baseline(None) as (old_block, old_inv):
        # All workers join the same torch extension build lock, with distinct
        # extension names for the pinned and current CUDA sources.
        dist.barrier()
        if old_block._extension() is chol_block._extension():
            raise AssertionError("Baseline and checkout loaded the same CUDA extension")
        old_stats, expected = _snapshots(ref, old_inv, batches)
        stats, actual = _snapshots(fast, inverse_cholesky, batches)

    # Finish both DDP backwards on every rank before reporting any mismatch.
    error = None
    try:
        if old_stats != stats or stats.total_calls != len(batches) or stats.total_blocks == 0:
            raise AssertionError(f"unexpected routing {old_stats} -> {stats}")
        if expected.keys() != actual.keys():
            raise AssertionError("DDP output or gradient names differ")
        for name, value in expected.items():
            if value is None or actual[name] is None:
                raise AssertionError(f"{name} is missing")
            identical(f"rank {rank} {name}", value, actual[name])
    except AssertionError as exc:
        error = exc
    failed = torch.tensor(int(error is not None), device="cuda")
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        raise error or AssertionError("DDP bitwise mismatch on another rank")
    if dist.get_rank() == 0:
        print(f"PASS BF16 SKA on {dist.get_world_size()} ranks, {len(actual)} tensors per rank "
              "bitwise identical across two microbatches including local and DDP gradients", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bitwise", action="store_true",
                        help="compare against the previous fused implementation at bd2f263")
    args = parser.parse_args()
    if args.bitwise:
        enable_determinism(warn_only=True)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        cfg = resolve_run_spec(ROOT / "configs/runs/peer/ska-1p5b-matched.yaml").model
        if args.bitwise:
            return _bitwise(cfg, rank)
        torch.manual_seed(17)
        ref = SKABlock(cfg).cuda()
        fast = SKABlock(replace(cfg, ska_chol_block_size=8, ska_readout_block_size=64)).cuda()
        fast.load_state_dict(ref.state_dict(), strict=True)
        ref = DDP(ref, device_ids=[rank])
        fast = DDP(fast, device_ids=[rank], gradient_as_bucket_view=True)
        torch.manual_seed(71 + dist.get_rank())
        errors = []
        for micro in range(2):
            data = torch.randn(1, 2048, cfg.d_model, device="cuda")
            dy = torch.randn_like(data)
            outputs = []
            for model in (ref, fast):
                h = data.detach().requires_grad_()
                with fast.no_sync() if model is fast and micro == 0 else nullcontext():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        y = model(h)
                    y.backward(dy / 2)
                outputs.append(((y - h).detach(), h.grad - dy / 2))
            for a, b in zip(*outputs):
                errors.append(relative_error(a, b))
        params = [relative_error(a.grad, b.grad) for a, b in zip(ref.parameters(), fast.parameters())]
        stats = torch.stack([torch.stack(errors[::2]).max(), torch.stack(errors[1::2]).max(),
                             torch.stack(params).max()])
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        if dist.get_rank() == 0:
            print(f"BF16 SKA across {dist.get_world_size()} ranks. Worst relative L2 "
                  f"[residual output, residual dInput, DDP parameter grad] = {stats.tolist()}")
        if not (torch.isfinite(stats).all() and stats.max() <= 1e-2):
            raise AssertionError(f"BF16 DDP parity failed: {stats.tolist()}")
    finally:
        dist.destroy_process_group()


def relative_error(a, b):
    return (a - b).norm() / a.norm().clamp_min(1e-5)


if __name__ == "__main__":
    main()
