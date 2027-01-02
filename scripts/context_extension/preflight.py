"""One GPU. Compare native forward/backward to rematerialized training without updates."""

import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from adapters import load, set_readout, hidden
from plan import Corpus, save_parity
from train import tiled_ce


def compare(model, kind, ids, readout, parity=None):
    model.train()
    x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()

    def measure(ref):
        set_readout(model, kind, 0 if ref else readout)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(812)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            if ref:
                result = model(x)
                logits = result["logits"] if kind == "ska" else result.logits
                loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
                end = logits[:, -1].detach().float().clone()
                del result, logits
            else:
                h = hidden(model, kind, x, remat=True)
                loss = tiled_ce(model.lm_head, h, y)
                # Match the final CE tile's shape when reading last-position logits.
                with torch.no_grad():
                    end = model.lm_head(h[:, -512:])[:, -1].float().clone()
        loss.backward()
        grads = {
            k: p.grad.detach().cpu().clone()
            for k, p in model.named_parameters()
            if p.grad is not None
        }
        if not grads or not torch.isfinite(loss) or not torch.isfinite(end).all():
            raise ValueError("nonfinite forward or no gradients")
        return loss.item(), end, grads

    n0, z0, g0 = measure(True)
    n1, z1, g1 = measure(False)
    if g0.keys() != g1.keys():
        raise ValueError("changed gradient coverage")
    rel = lambda a, b: float((a - b).norm() / a.norm().clamp_min(1e-20))
    num = sum(float((g0[k] - g1[k]).norm()) ** 2 for k in g0)
    den = sum(float(w.norm()) ** 2 for w in g0.values())
    if not den > 0:
        raise ValueError("zero reference gradient")
    stats = dict(
        nll=n0,
        nll_abs=abs(n1 - n0),
        logit_rel=rel(z0, z1),
        grad_rel=(num / den) ** 0.5,
        grad_tensors=len(g0),
    )
    print(json.dumps(stats, allow_nan=False), flush=True)
    if not (stats["nll_abs"] < 0.005 and stats["logit_rel"] < 0.02 and stats["grad_rel"] < 0.05):
        raise ValueError("investigate native vs training-path discrepancy")
    if parity:
        save_parity(parity, kind, ids.cpu().numpy(), n0, den**0.5, z0.cpu().numpy())
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", required=True, choices=["ska", "siso", "mimo"])
    p.add_argument("--readout", type=int, choices=[0, 64], default=0)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--parity", type=Path)
    opts = p.parse_args()
    doc = Corpus(opts.data).rows("dev")[0:1, -2049:]
    net = load(opts.kind, opts.base)
    compare(
        net,
        opts.kind,
        torch.tensor(doc, device="cuda", dtype=torch.long),
        opts.readout,
        opts.parity,
    )
