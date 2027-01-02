"""Fixed-length unpadded scoring of natural tails and counterfactual record pairs."""

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from compare import METRICS, read
from plan import TOKENIZER, Corpus, digest, load_tokenizer
from stimuli import probes

NATURAL = ("nll", "half_gain", "short_gain", "swap_gain")


def position_values(logits, codes):
    """Tie-safe eight-way accuracy, full vocabulary hit, and directional log odds."""
    if len(codes) != 8:
        raise ValueError("invalid codes or logits")
    picked = logits[:, codes]
    correct = picked[:2, :2].diagonal()
    hit = (correct == picked.amax(dim=1)) & ((picked == correct[:, None]).sum(1) == 1)
    greedy = (correct == logits.amax(dim=1)) & ((logits == correct[:, None]).sum(1) == 1)
    margin = (picked[0, 0] - picked[0, 1] + picked[1, 1] - picked[1, 0]) / 2
    return torch.stack(
        (
            hit.float().mean(),
            hit.all().float(),
            greedy.float().mean(),
            margin,
            torch.isfinite(logits).all(),
        )
    )


def positions(logits, codes):
    acc8, both, top1, margin, valid = position_values(logits, codes).tolist()
    if not valid:
        raise ValueError("invalid codes or logits")
    return {"acc8": acc8, "both": both, "top1": top1, "margin": margin}


def _reference(path, info, pairs):
    """Only complete runs with an identical scoring identity can supply baselines."""
    if path is None:
        return {}
    head, rows = read(path)
    allowed = [dict(info, reset="none", records=8, cue=False)]
    # A load control can also reuse a full-length cue control's natural fields.
    if info["reset"] == "none" and info["records"] == 32 and not info["cue"]:
        allowed.append(dict(allowed[0], cue=True))
    if head["pairs"] != pairs or head["meta"] not in allowed:
        raise ValueError("incompatible reuse source")
    if any(not math.isfinite(row[k]) for row in rows for k in METRICS):
        raise ValueError("nonfinite reuse source")
    by_doc = {}
    for row in rows:
        by_doc.setdefault(row["doc"], {})[row["length"]] = row
    return by_doc


@torch.no_grad()
def score(args, model=None):
    """Score global pairs [start, stop), optionally using an already loaded eval model.

    The header always describes the merged run. Workers may share a verified corpus,
    tokenizer and checkpoint identity across successive calls in the same process.
    """
    from adapters import hidden, load, set_readout

    data = getattr(args, "corpus", None)
    if data is None:
        data = Corpus(args.data)
    rows = data.rows(args.split)
    m = args.pairs if args.pairs is not None else len(rows) // 2
    start = getattr(args, "start", 0)
    stop = getattr(args, "stop", None)
    if stop is None:
        stop = m
    if not 0 <= start < stop <= m <= len(rows) // 2 or args.out.exists():
        raise ValueError("invalid pair count, shard range or output exists")
    lengths = sorted(set(args.lengths))
    if not lengths or any(n < 2048 or n & (n - 1) or n >= rows.shape[1] for n in lengths):
        raise ValueError("length must be a power of two from 2K through packed span")
    if args.reset != "none" and (args.kind != "ska" or lengths[0] <= 2048):
        raise ValueError("select SKA and lengths above 2K for branch resets")
    tok = getattr(args, "encoder", None)
    if tok is None:
        tok = load_tokenizer(args.tokenizer)
    tok_hash = digest(args.tokenizer / "tokenizer.json")

    @lru_cache(maxsize=4096)
    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    if data.meta.get("tokenizer_sha256", tok_hash) != tok_hash:
        raise ValueError("packed and evaluation tokenizer mismatch")
    info = {
        "kind": args.kind,
        "readout": args.readout,
        "reset": args.reset,
        "split": args.split,
        "signature": data.signature,
        "seed": args.seed,
        "records": args.records,
        "cue": args.cue,
        "step": 0,
        "arm": "base",
        "tokenizer": TOKENIZER,
        "tokenizer_hash": tok_hash,
        "script": digest(Path(__file__)) + digest(Path(__file__).with_name("stimuli.py")),
        "adapter": digest(Path(__file__).with_name("adapters.py")),
    }
    preloaded = model is not None
    if not preloaded:
        model = load(args.kind, args.base)
        set_readout(model, args.kind, args.readout)
        model.eval()
    elif model.training:
        raise ValueError("preloaded model must be in evaluation mode")
    if args.weights and preloaded:
        meta = args.weight_meta
        info.update(step=meta["step"], arm=meta["arm"], lr=meta["lr"], weight_hash=args.weight_hash)
    elif args.weights:
        state = torch.load(args.weights, map_location="cpu", weights_only=True, mmap=True)
        sig = state["signature"]
        if (sig["kind"], sig["data"], sig["readout"]) != (args.kind, data.signature, args.readout):
            raise ValueError("continuation or corpus identity mismatch")
        model.load_state_dict(state["model"], strict=True)
        info.update(
            step=state["step"], arm=sig["arm"], lr=sig["lr"], weight_hash=digest(args.weights)
        )
        del state
    previous = _reference(getattr(args, "reuse", None), info, m)
    plain = args.reset == "none" and not args.cue and args.records == 8
    device = next(model.parameters()).device

    input_tokens = 0

    def logits(x, k, reset="none"):
        nonlocal input_tokens
        input_tokens += len(x)
        ids = torch.from_numpy(x)[None].to(device=device, dtype=torch.long, non_blocking=True)
        h = hidden(model, args.kind, ids, reset=reset)
        return model.lm_head(h[0, -k:]).float()

    def nll(x, y, reset="none"):
        z = logits(x, len(y), reset)
        v, valid = torch.stack((F.cross_entropy(z, y), torch.isfinite(z).all())).tolist()
        if not valid or not math.isfinite(v):
            raise FloatingPointError("invalid logits or NLL")
        return v

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Cache BF16 casts only during this fixed checkpoint. Exit before the
    # worker can update the model in place. Losses and logits stay FP32.
    with (
        args.out.open("x") as f,
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
    ):
        print(json.dumps({"meta": info, "pairs": m, "lengths": lengths}), file=f, flush=True)
        if getattr(args, "eval_batch_tokens", 0):
            from h200_eval import run as grouped

            count, results = grouped(args, model, rows, start, stop, lengths, previous, encode)
            for key in sorted(results):
                print(json.dumps(results[key], allow_nan=False), file=f)
            print(json.dumps({"complete": True}), file=f)
            return count
        for j in range(2 * start, 2 * stop):
            # Use the global document index for the foil, RNG stream and depth.
            base = rows[j, -lengths[-1] - 1 : -1].astype(np.int64)
            other = rows[j ^ 1, -lengths[-1] - 1 : -1].astype(np.int64)
            y = torch.from_numpy(rows[j, -256:].astype(np.int64)).to(device, non_blocking=True)
            prior = previous.get(j, {})
            cache = {n: rec["nll"] for n, rec in prior.items()}

            def natural(n, cache=cache, base=base, y=y):
                if n not in cache:
                    cache[n] = nll(base[-n:], y)
                return cache[n]

            for n in lengths:
                if plain and n in prior:
                    print(json.dumps(prior[n], allow_nan=False), file=f, flush=True)
                    continue
                x = base[-n:]
                if args.reset == "none" and n in prior:
                    metrics = {key: prior[n][key] for key in NATURAL}
                else:
                    # A reset changes full-context and foil predictions, never the
                    # short/half references. Use raw losses for exact subtraction.
                    foil = np.concatenate((other[-n : -n // 2], x[-n // 2 :]))
                    loss = natural(n) if args.reset == "none" else nll(x, y, args.reset)
                    metrics = {
                        "nll": loss,
                        "half_gain": natural(n // 2) - loss,
                        "short_gain": natural(2048) - loss,
                        "swap_gain": nll(foil, y, args.reset) - loss,
                    }
                depth = (0.05, 0.25, 0.45)[j % 3]
                p, q, codes, lag = probes(x, encode, [args.seed, j], args.records, depth, args.cue)
                hits = positions(torch.cat([logits(u, 1, args.reset) for u in (p, q)]), codes)
                rec = dict(
                    pair=j // 2,
                    doc=j,
                    length=n,
                    depth=depth,
                    lag=lag,
                    **metrics,
                    **hits,
                )
                print(json.dumps(rec, allow_nan=False), file=f, flush=True)
        print(json.dumps({"complete": True}), file=f)
    return input_tokens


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
    p.add_argument("--start", type=int, default=0, help="First global pair index (inclusive)")
    p.add_argument("--stop", type=int, help="End global pair index (exclusive)")
    p.add_argument("--reuse", type=Path, help="Completed plain evaluation for this checkpoint")
    p.add_argument("--records", type=int, default=8)
    p.add_argument("--cue", action="store_true")
    p.add_argument("--seed", type=int, default=71)
    score(p.parse_args())
