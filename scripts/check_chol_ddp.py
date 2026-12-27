"""Distributed numerical comparison of the matched SKA training block."""
from contextlib import nullcontext
from dataclasses import replace
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experimentation.run.resolve import resolve_run_spec
from koopman_lm.modules.seq.ska_block import SKABlock


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        cfg = resolve_run_spec(ROOT / "configs/runs/peer/ska-1p5b-matched.yaml").model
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
