"""Compare the two fused SKA implementations on the same GPU and inputs.

The baseline is the last selective-fallback commit. In a shallow checkout,
point CHOL_BASELINE_DIR or --baseline-dir at an unpacked copy of that tree.
"""
import argparse
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experimentation.training.repro import enable_determinism
from koopman_lm.kernels import chol_block, chol_stats, inverse_cholesky, lin_alg
from koopman_lm.kernels.chunk_stats import causal_normalize, symmetric_key_value

BASELINE = "bd2f263824b7508e74242e7d31fa7e2fd2ccecb6"
FILES = {
    "chol_block.py": "90d78cfa04f3c29c2305b7e9578e10801a954a68f294d0db190c3b5ae523bd9b",
    "inverse_cholesky.py": "6c885d6ea2cd0f3114c79da0fb83c4e284d66f3d6d9ce7eb84f145d2cc17c22c",
    "csrc/chol_block.cu": "c31b6984c85a119777296415abb2378c160ad93b3018ca9258e89491fedcd6c6",
}


def copy_baseline(target, directory=None):
    """Materialize only the three pinned source files in a temporary kernels directory."""
    target = Path(target)
    (target / "csrc").mkdir(parents=True, exist_ok=True)
    directory = directory or os.getenv("CHOL_BASELINE_DIR")
    for name, expected in FILES.items():
        path = "koopman_lm/kernels/" + name
        if directory:
            data = (Path(directory) / path).read_bytes()
        else:
            try:
                data = subprocess.check_output(["git", "show", f"{BASELINE}:{path}"], cwd=ROOT)
            except (FileNotFoundError, subprocess.CalledProcessError) as exc:
                raise SystemExit(f"Fetch {BASELINE} or pass --baseline-dir PATH") from exc
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f"{path} does not match {BASELINE}")
        dest = target / name
        dest.unlink(missing_ok=True)
        dest.write_bytes(data)


@contextmanager
def baseline(directory):
    # Keep relative imports on their own version of the core/readout. Share
    # the unchanged scan and counters so both paths use the same capture.
    with TemporaryDirectory() as tmp:
        package = Path(tmp) / "_ska_before"
        copy_baseline(package, directory)
        (package / "__init__.py").touch()
        sys.path.insert(0, tmp)
        sys.modules["_ska_before.lin_alg"] = lin_alg
        sys.modules["_ska_before.chol_stats"] = chol_stats
        try:
            from _ska_before import chol_block as old_block, inverse_cholesky as old_inv
            yield old_block, old_inv
        finally:
            sys.path.remove(tmp)
            for name in list(sys.modules):
                if name == "_ska_before" or name.startswith("_ska_before."):
                    del sys.modules[name]


def identical(label, a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        raise AssertionError(f"{label} shape or dtype differs")
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise AssertionError(f"{label} contains nonfinite values")
    # Compare storage bits, including the sign of zero. Flatten handles scalars.
    left = a.contiguous().flatten().view(torch.uint8)
    right = b.contiguous().flatten().view(torch.uint8)
    if not torch.equal(left, right):
        count = (left != right).view(-1, a.element_size()).any(-1).sum().item()
        raise AssertionError(f"{label} differs at {count}/{a.numel()} elements, "
                             f"max absolute difference {(a - b).abs().max().item()}")


def compare(label, run, before, after, mixed=None):
    def capture(impl):
        stats = chol_stats.CholStats()
        with stats.capture():
            outputs = run(*impl)
        return stats, outputs

    old_stats, expected = capture(before)
    stats, actual = capture(after)
    if stats != old_stats or stats.total_calls != 1 or stats.total_blocks == 0:
        raise AssertionError(f"{label} unexpected routing {old_stats} -> {stats}")
    if mixed is True and not 0 < stats.fallback_blocks < stats.total_blocks:
        raise AssertionError(f"{label} did not exercise mixed routing")
    if mixed is False and stats.fallback_blocks:
        raise AssertionError(f"{label} unexpected fallback")
    if expected.keys() != actual.keys():
        raise AssertionError(f"{label} output or gradient keys differ")
    for name, tensor in expected.items():
        identical(f"{label} {name}", tensor, actual[name])
    print(f"PASS {label} | {len(actual)} tensors bitwise identical | {stats.summary()}", flush=True)


def fp32(size, mixed, seed, batch=2):
    length, heads = (139, 3) if mixed else (2048, 8)
    gen = torch.Generator().manual_seed(seed)
    z, q, gate, v, dy = [torch.randn(batch, length, heads, d, generator=gen, device="cpu").cuda()
                         for d in (32, 32, 1, 180, 180)]
    x, vbar = symmetric_key_value(causal_normalize(z, 32**0.5), gate[..., 0].sigmoid(), v)
    query = causal_normalize(q, 32**0.5)
    if mixed:
        # Include a flagged final partial tile, a recovering head and clean heads.
        x[0, :, 0] = 0
        x[1, :72, 1] = 0

    def run(block, inv):
        keys, queries, values = [a.detach().requires_grad_() for a in (x, query, vbar)]
        xk = block.cuda_chol_core(keys, queries, 0.008, size)
        y = inv.blocked_value_readout(keys, xk, values, 64)
        dxk, dx, dq, dv = torch.autograd.grad(y, (xk, keys, queries, values), dy)
        return dict(XK=xk.detach(), Y=y.detach(), dXK=dxk, dX=dx, dQ=dq, dVbar=dv)

    return run


def bf16(batch=2, size=8):
    from experimentation.run.resolve import resolve_run_spec
    from koopman_lm.modules.seq.ska_block import SKABlock

    cfg = resolve_run_spec(ROOT / "configs/runs/peer/ska-1p5b-matched.yaml").model
    torch.manual_seed(17)
    model = SKABlock(replace(cfg, ska_chol_block_size=size, ska_readout_block_size=64)).cuda()
    data = torch.randn(batch, 2048, cfg.d_model, device="cuda")
    dy = torch.randn_like(data)

    def run(block, inv):
        # SKAModule imports the entry point during forward. Keep the very
        # same module, input, weights and output cotangent for both passes.
        h = data.detach().requires_grad_()
        with patch.object(inverse_cholesky, "ska_exact_inverse_cholesky",
                          inv.ska_exact_inverse_cholesky), torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(h)
        params = dict(model.named_parameters())
        dh, *grads = torch.autograd.grad(y, (h, *params.values()), dy)
        return {"Y": y.detach(), "dInput": dh, **dict(zip(params, grads, strict=True))}

    return run


def _run_shapes(before, after, *, sweep, remaining=False):
    # Compare old and new at identical geometry, never across batch or block sizes.
    batches = (2, 4, 8) if sweep or remaining else (2,)
    sizes = (4, 8, 16)
    for batch in batches:
        for size in sizes:
            if remaining and batch == 2:
                continue
            for seed in (17, 43, 72):
                compare(f"FP32 B{batch} T2048 H8 S{size} seed={seed}",
                        fp32(size, False, seed, batch), before, after, mixed=False)
            compare(f"FP32 mixed B{batch} T139 H3 S{size}",
                    fp32(size, True, 17, batch), before, after, mixed=True)
        for size in (sizes if sweep or remaining else (8,)):
            if remaining and (batch, size) == (2, 8):
                continue
            compare(f"BF16 SKABlock B{batch} T2048 S{size}", bf16(batch, size), before, after)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", help="checkout of bd2f263 (default CHOL_BASELINE_DIR or Git)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--remaining", action="store_true",
                      help="only the 32 FP32/BF16 cases missing from the recorded H200 results")
    mode.add_argument("--sweep", action="store_true",
                      help="check FP32 and BF16 at every microbatch 2/4/8 and block size 4/8/16")
    return parser.parse_args(argv)


def main():
    args = _parse_args()
    enable_determinism(warn_only=True)  # same settings as the throughput probe
    if not torch.cuda.is_available():
        raise SystemExit("Bitwise validation requires a CUDA GPU")
    print(f"Comparing {BASELINE} to checkout on {torch.cuda.get_device_name()}", flush=True)
    with baseline(args.baseline_dir) as before, torch.cuda.stream(torch.cuda.Stream()):
        after = (chol_block, inverse_cholesky)
        if before[0]._extension() is chol_block._extension():
            raise AssertionError("Baseline and checkout loaded the same CUDA extension")
        if not args.remaining:
            g = torch.eye(32, device="cuda").repeat(2, 1, 1)
            g[0, 0, 0] = -1e-5  # the first matrix requires the original jitter retry
            identical("jitter retry", before[1].prefix_inverse_factors(g),
                      inverse_cholesky.prefix_inverse_factors(g, overlap=True))
            print("PASS jitter retry bitwise identical", flush=True)
        _run_shapes(before, after, sweep=args.sweep, remaining=args.remaining)


if __name__ == "__main__":
    main()
