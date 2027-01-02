"""Fixed-length unpadded scoring of natural tails and counterfactual record pairs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from plan import Corpus, digest, TOKENIZER, load_tokenizer


from stimuli import probes


def positions(logits, codes):
    """Tie-safe eight-way accuracy, full vocabulary hit, and directional log odds."""
    if len(codes) != 8 or not torch.isfinite(logits).all():
        raise ValueError("invalid codes or logits")
    picked = logits[:, codes]
    correct = picked[:2, :2].diagonal()
    hit = (correct == picked.amax(dim=1)) & ((picked == correct[:, None]).sum(1) == 1)
    greedy = (correct == logits.amax(dim=1)) & ((logits == correct[:, None]).sum(1) == 1)
    margin = (picked[0, 0] - picked[0, 1] + picked[1, 1] - picked[1, 0]) / 2
    return dict(
        acc8=hit.float().mean().item(),
        both=hit.all().float().item(),
        top1=greedy.float().mean().item(),
        margin=margin.item(),
    )


@torch.no_grad()
def score(args):
    from adapters import hidden, load, set_readout

    data = Corpus(args.data)
    rows = data.rows(args.split)
    m = args.pairs if args.pairs is not None else len(rows) // 2
    if not 1 <= m <= len(rows) // 2 or args.out.exists():
        raise ValueError("invalid pair count or output exists")
    lengths = sorted(set(args.lengths))
    if any(n < 2048 or n & (n - 1) or n >= rows.shape[1] for n in lengths):
        raise ValueError("length must be a power of two from 2K through packed span")
    if args.reset != "none" and (args.kind != "ska" or lengths[0] <= 2048):
        raise ValueError("select SKA and lengths above 2K for branch resets")
    tok = load_tokenizer(args.tokenizer)
    tok_hash = digest(args.tokenizer / "tokenizer.json")

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    if data.meta.get("tokenizer_sha256", tok_hash) != tok_hash:
        raise ValueError("packed and evaluation tokenizer mismatch")
    model = load(args.kind, args.base)
    set_readout(model, args.kind, args.readout)
    info = dict(
        kind=args.kind,
        readout=args.readout,
        reset=args.reset,
        split=args.split,
        signature=data.signature,
        seed=args.seed,
        records=args.records,
        cue=args.cue,
        step=0,
        arm="base",
        tokenizer=TOKENIZER,
        tokenizer_hash=tok_hash,
        script=digest(Path(__file__)) + digest(Path(__file__).with_name("stimuli.py")),
        adapter=digest(Path(__file__).with_name("adapters.py")),
    )
    if args.weights:
        state = torch.load(args.weights, map_location="cpu", weights_only=True, mmap=True)
        sig = state["signature"]
        if (sig["kind"], sig["data"], sig["readout"]) != (args.kind, data.signature, args.readout):
            raise ValueError("continuation or corpus identity mismatch")
        model.load_state_dict(state["model"], strict=True)
        info.update(
            step=state["step"], arm=sig["arm"], lr=sig["lr"], weight_hash=digest(args.weights)
        )
        del state
    model.eval()

    def logits(x, k, reset="none"):
        ids = torch.tensor(x[None], dtype=torch.long, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = hidden(model, args.kind, ids, reset=reset)
            z = model.lm_head(h[0, -k:]).float()
        if not torch.isfinite(z).all():
            raise FloatingPointError("invalid logits")
        return z

    def nll(x, y, reset="none"):
        v = F.cross_entropy(
            logits(x, len(y), reset), torch.tensor(y.copy(), device="cuda", dtype=torch.long)
        )
        if not math.isfinite(v.item()):
            raise FloatingPointError("invalid NLL")
        return v.item()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        print(json.dumps(dict(meta=info, pairs=m, lengths=lengths)), file=f, flush=True)
        for j in range(m * 2):
            base = rows[j, :-1].astype(np.int64)
            other = rows[j ^ 1, :-1].astype(np.int64)
            y = rows[j, -256:].astype(np.int64)
            cache = {}

            def natural(n):
                if n not in cache:
                    cache[n] = nll(base[-n:], y)
                return cache[n]

            for n in lengths:
                x = base[-n:]
                foil = np.concatenate((other[-n : -n // 2], x[-n // 2 :]))
                loss = natural(n) if args.reset == "none" else nll(x, y, args.reset)
                depth = (0.05, 0.25, 0.45)[j % 3]
                p, q, codes, lag = probes(x, encode, [args.seed, j], args.records, depth, args.cue)
                hits = positions(torch.cat([logits(u, 1, args.reset) for u in (p, q)]), codes)
                rec = dict(
                    pair=j // 2,
                    doc=j,
                    length=n,
                    depth=depth,
                    lag=lag,
                    nll=loss,
                    half_gain=natural(n // 2) - loss,
                    short_gain=natural(2048) - loss,
                    swap_gain=nll(foil, y, args.reset) - loss,
                    **hits,
                )
                print(json.dumps(rec, allow_nan=False), file=f, flush=True)
        print(json.dumps(dict(complete=True)), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--readout", type=int, choices=[0, 64], default=0)
    p.add_argument("--kind", required=True, choices=["ska", "siso", "mimo"])
    for name in ("base", "tokenizer", "out", "data", "weights"):
        p.add_argument("--" + name, required=name != "weights", type=Path)
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--reset", default="none", choices=["none", "both", "ska", "mamba", "last2"])
    p.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192, 16384])
    p.add_argument("--pairs", type=int)
    p.add_argument("--records", type=int, default=8)
    p.add_argument("--cue", action="store_true")
    p.add_argument("--seed", type=int, default=71)
    score(p.parse_args())
