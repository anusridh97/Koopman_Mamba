"""Synthetic one-head FP32 check for the frozen branch. No checkpoint needed."""

import argparse
import json

import torch
from koopman_lm.kernels.inverse_cholesky import ska_exact_inverse_cholesky


def check(n, device):
    torch.manual_seed(101)
    shape = (1, n, 1)
    x = torch.randn(*shape, 32, device=device) * 0.1
    q = torch.randn_like(x) * 0.1
    v = torch.randn(*shape, 180, device=device) * 0.1
    grad = torch.randn_like(v)
    grad[:, :-256] = 0
    args = [z.requires_grad_() for z in (x, q, v)]

    def run(block):
        out = ska_exact_inverse_cholesky(*args, 0.008, 1, readout_block_size=block)
        dx, dq, dv = torch.autograd.grad(out, args, grad)
        return [a.detach() for a in (out, dx, dq, dv)]

    ref = run(0)
    new = run(64)
    errors = {
        k: float((a - b).norm() / a.norm())
        for k, a, b in zip(("forward", "dx", "dq", "dv"), ref, new)
    }
    result = dict(
        length=n,
        device=device,
        relative_l2=errors,
        first_key_grad_norm=float(new[1][0, 0].norm()),
        first_value_grad_norm=float(new[3][0, 0].norm()),
    )
    print(json.dumps(result), flush=True)
    if not all(0 <= e < 1e-4 for e in errors.values()) or not result["first_value_grad_norm"] > 0:
        raise ValueError("blocked readout failed the synthetic check")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--lengths", type=int, nargs="+", default=[2048, 8192])
    a = p.parse_args()
    for n in a.lengths:
        check(n, a.device)
