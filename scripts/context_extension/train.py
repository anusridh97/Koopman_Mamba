"""Separate, bounded continuation. Requires a new output directory for each invocation."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time
import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch import distributed as dist

from plan import length, rate, bank, BATCH, Corpus, digest


def segments(rows, n, micro):
    """Matched shifted labels across reset boundaries, no discarded target."""
    if (rows.shape[1] - 1) % n:
        raise ValueError("context must divide source window")
    x = rows[:, :-1].reshape(-1, n)
    y = rows[:, 1:].reshape(-1, n)
    if micro < 1 or x.shape[0] % micro:
        raise ValueError("microbatch must divide per-rank examples")
    for start in range(0, len(x), micro):
        yield x[start : start + micro], y[start : start + micro]


def tiled_ce(head, h, labels, tile=512):
    def ce(u, y):
        return F.cross_entropy(head(u).float(), y, reduction="sum")

    h, y = h.flatten(0, 1), labels.flatten()
    return sum(
        checkpoint(ce, u, v, use_reentrant=False) for u, v in zip(h.split(tile), y.split(tile))
    ) / len(y)


class Loss(torch.nn.Module):
    def __init__(self, model, kind):
        super().__init__()
        self.net = model
        self.kind = kind

    def forward(self, x, y):
        from adapters import hidden

        h = hidden(self.net, self.kind, x, remat=True)
        return tiled_ce(self.net.lm_head, h, y)


def training(args):
    from adapters import load, set_readout
    from experimentation.training.optim import param_groups

    if not torch.cuda.is_available():
        raise RuntimeError("The checkpoint runs require CUDA; use the separate CPU tests here.")
    if not 0 < args.lr <= 0.001 or not 1 <= args.until <= 512 or args.save_every < 1:
        raise ValueError("check lr, update cap and save frequency")
    if args.out.exists():
        raise FileExistsError("use a fresh output path")
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    torch.manual_seed(42)
    data = Corpus(args.data)
    if args.until > data.meta["steps"]:
        raise ValueError("pack a longer run in advance")
    if world > 1:
        dist.barrier()
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    model = load(args.kind, args.base)
    set_readout(model, args.kind, args.readout)
    model.train()
    trainable = Loss(model, args.kind)
    if world > 1:
        trainable = torch.nn.parallel.DistributedDataParallel(
            trainable, device_ids=[local], gradient_as_bucket_view=True, broadcast_buffers=False
        )
    opt = torch.optim.AdamW(
        param_groups(model, 0.1), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True
    )
    signature = dict(
        kind=args.kind,
        readout=args.readout,
        arm=args.arm,
        data=data.signature,
        lr=args.lr,
        world=world,
        source={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
    )
    first = 1
    if args.previous:
        state = torch.load(args.previous, map_location="cpu", weights_only=True, mmap=True)
        if signature != state["signature"]:
            raise ValueError("continuation mismatch")
        first = state["step"] + 1
        model.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
        del state
    if first > args.until:
        raise ValueError("no new updates requested")
    if rank == 0:
        (args.out / "run.json").write_text(
            json.dumps(
                dict(
                    signature=signature, first=first, until=args.until, previous=str(args.previous)
                ),
                indent=2,
            )
        )
    for step in range(first, args.until + 1):
        rows = data.batch(step, rank, world)
        n = length(args.arm, step)
        # Hold microbatch input token count fixed between arms on each update.
        micro = bank(step) // n
        accum = len(rows)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        lr = rate(step, args.lr)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        val = torch.zeros((), device="cuda")
        batch = torch.tensor(rows, dtype=torch.long, device="cuda")
        for i, (x, y) in enumerate(segments(batch, n, micro)):
            scope = trainable.no_sync() if world > 1 and i + 1 < accum else nullcontext()
            with scope:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = trainable(x.contiguous(), y.contiguous()) / accum
                val += loss.detach()
                loss.backward()
        if world > 1:
            dist.all_reduce(val)
            val /= world
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if not math.isfinite(val.item()):
            raise FloatingPointError("nonfinite loss")
        opt.step()
        elapsed = torch.tensor(
            [0.0, float(torch.cuda.max_memory_allocated())], dtype=torch.float64, device="cuda"
        )
        torch.cuda.synchronize()
        elapsed[0] = time.monotonic() - start
        if world > 1:
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        if rank == 0:
            rec = dict(
                step=step,
                context=n,
                global_tokens=step * BATCH,
                lr=lr,
                nll=val.item(),
                grad_preclip=norm.item(),
                seconds=elapsed[0].item(),
                tps=BATCH / elapsed[0].item(),
                max_alloc_gib=elapsed[1].item() / 2**30,
            )
            print(json.dumps(rec), flush=True)
            with (args.out / "updates.jsonl").open("a") as f:
                print(json.dumps(rec), file=f)
        if step == args.until or step % args.save_every == 0:
            if rank == 0:
                dest = args.out / f"step-{step:04}.pt"
                tmp = dest.with_suffix(".partial")
                with tmp.open("xb") as f:
                    torch.save(
                        dict(
                            model=model.state_dict(),
                            optimizer=opt.state_dict(),
                            step=step,
                            signature=signature,
                        ),
                        f,
                    )
                    f.flush()
                    os.fsync(f.fileno())
                tmp.rename(dest)
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--readout", type=int, choices=[0, 64], default=0)
    p.add_argument("--kind", required=True, choices=["ska", "mimo", "siso"])
    p.add_argument("--arm", required=True, choices=["reset", "direct", "ladder"])
    for name in ("base", "out", "data", "previous"):
        p.add_argument("--" + name, required=name != "previous", type=Path)
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--save-every", type=int, default=64)
    training(p.parse_args())
