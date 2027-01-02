"""Measure short-context perplexity on the historical held-out data, no optimizer."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from adapters import hidden, load, set_readout
from plan import digest

from identities import REFERENCE, VAL


@torch.no_grad()
def run(a):
    file = a.val / "train.bin"
    if digest(file) != VAL:
        raise ValueError("need the archived 19,000,089-token validation shard")
    t = np.memmap(file, mode="r", dtype="<u4")
    if len(t) != 19000089 or t.max() >= 128256:
        raise ValueError("unexpected validation shard")
    net = load(a.kind, a.base).eval()
    set_readout(net, a.kind, a.readout)
    if a.weights:
        s = torch.load(a.weights, map_location="cpu", mmap=True, weights_only=True)
        if (s["signature"]["kind"], s["signature"]["readout"]) != (a.kind, a.readout):
            raise ValueError("model mismatch")
        net.load_state_dict(s["model"], strict=True)
        del s
    count = 9276 if a.windows is None else a.windows
    if not 0 < count <= 9276 or a.batch < 1:
        raise ValueError("invalid count or batch")
    loss = 0.0
    for i in range(0, count, a.batch):
        z = torch.tensor(
            t[2048 * i : 2048 * min(count, i + a.batch) + 1], device="cuda", dtype=torch.long
        )
        x, y = z[:-1].view(-1, 2048), z[1:].view(-1, 2048)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = hidden(net, a.kind, x)
            pieces = [
                F.cross_entropy(net.lm_head(u).float(), v, reduction="sum")
                for u, v in zip(h.flatten(0, 1).split(512), y.flatten().split(512))
            ]
            loss += sum(pieces).item()
    nll = loss / (count * 2048)
    if not math.isfinite(nll):
        raise ValueError("invalid loss")
    result = dict(
        kind=a.kind,
        weights=str(a.weights or a.base),
        readout=a.readout,
        windows=count,
        tokens=count * 2048,
        nll=nll,
        ppl=math.exp(nll),
        archive_ppl=REFERENCE[a.kind],
    )
    if count == 9276 and not a.weights:
        result["relative_change_vs_archive"] = math.exp(nll) / REFERENCE[a.kind] - 1
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", required=True, choices=list(REFERENCE))
    p.add_argument("--readout", type=int, choices=[0, 64], default=0)
    for name in ("base", "val", "weights"):
        p.add_argument("--" + name, type=Path, required=name != "weights")
    p.add_argument("--windows", type=int)
    p.add_argument("--batch", type=int, default=1)
    run(p.parse_args())
