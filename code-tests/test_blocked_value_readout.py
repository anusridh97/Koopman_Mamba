"""Exact SKA readout, from isolated causal writes to the matched model config."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from experimentation.run.resolve import load_materialized_spec, resolve_run_spec, to_flat_dict
from experimentation.run.spec import group_id, run_id
from experimentation.run.train_argv import build_train_argv, write_model_config
from koopman_lm.config import build_config, config_hash
from koopman_lm.kernels.chunk_stats import causal_normalize, symmetric_key_value
from koopman_lm.kernels.inverse_cholesky import blocked_value_readout, ska_exact_inverse_cholesky
from koopman_lm.kernels.lin_alg import exclusive_cumsum
from koopman_lm.modules.seq.ska_block import SKABlock

pytestmark = pytest.mark.correctness
SPEC = Path(__file__).resolve().parents[1] / "configs/runs/peer/ska-1p5b-matched.yaml"


def _inputs(T, dtype=torch.float64, B=2, H=2, rank=8, width=11, seed=17):
    g = torch.Generator().manual_seed(seed)
    z, q, v, gate, dy = [
        torch.randn(B, T, H, d, dtype=dtype, generator=g)
        for d in (rank, rank, width, 1, width)
    ]
    x, vbar = symmetric_key_value(causal_normalize(z, rank**0.5), gate[..., 0].sigmoid(), v)
    return (x, causal_normalize(q, rank**0.5), vbar), dy


def _forward_adjoint(inputs, dy, k, size):
    leaves = [a.detach().requires_grad_() for a in inputs]
    y = ska_exact_inverse_cholesky(*leaves, 0.008, k, readout_block_size=size)
    return (y.detach(), *torch.autograd.grad(y, leaves, dy))


@pytest.mark.parametrize("T", [1, 2, 7, 8, 9, 17])
@pytest.mark.parametrize("k", [1, 2])
def test_full_operator_with_partial_and_cross_block_prefixes(T, k):
    inputs, dy = _inputs(T)
    dense = _forward_adjoint(inputs, dy, k, 0)
    blocked = _forward_adjoint(inputs, dy, k, 8)
    for a, b in zip(dense, blocked):
        torch.testing.assert_close(a, b, atol=2e-10, rtol=2e-10)


def test_readout_gradcheck():
    inputs, _ = _inputs(7, B=1, H=1, rank=2, width=3)
    assert torch.autograd.gradcheck(
        lambda *args: blocked_value_readout(*args, 3),
        tuple(a.requires_grad_() for a in inputs))


def _unpacked_readout(x, xk, vbar, size):
    """Pre-packing readout from bd2f263, with separate matmul batch reshapes."""
    b, t, h, _ = x.shape
    size = min(size, t)
    pad = (-t) % size
    blocks = (t + pad) // size

    def tiles(a):
        if pad:
            a = torch.nn.functional.pad(a, (0, 0, 0, 0, 0, pad))
        return a.reshape(b, blocks, size, h, a.shape[-1]).transpose(2, 3)

    kt, q, v = tiles(x).mT, tiles(xk), tiles(vbar)
    y = torch.tril(q @ kt, diagonal=-1) @ v
    if blocks > 1:
        y = q @ exclusive_cumsum(kt @ v, dim=1) + y
    return y.transpose(2, 3).reshape(b, blocks * size, h, vbar.shape[-1])[:, :t]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("length,heads", [(17, 1), (129, 8), (2048, 8)])
def test_packed_readout_bitwise(device, length, heads):
    inputs, dy = _inputs(length, torch.float32, B=2, H=heads, rank=32, width=180)
    leaves = [a.to(device).requires_grad_() for a in inputs]
    dy = dy.to(device)

    def evaluate(fn):
        y = fn(*leaves, 64)
        return y.detach(), *torch.autograd.grad(y, leaves, dy)

    old = evaluate(_unpacked_readout)
    new = evaluate(blocked_value_readout)
    for name, a, b in zip(("y", "dx", "dxk", "dvbar"), old, new):
        assert torch.isfinite(b).all(), name
        assert torch.equal(a.view(torch.int32), b.view(torch.int32)), name


@pytest.mark.parametrize("write", [0, 3, 4, 7, 8])
def test_write_is_visible_only_to_later_queries_and_adjoint_is_exclusive(write):
    # Includes last and first tokens of full blocks, plus a one-token tail.
    x = torch.ones(1, 9, 1, 1)
    v = torch.zeros_like(x)
    v[:, write] = 1
    v.requires_grad_()
    y = blocked_value_readout(x, x, v, 4)
    assert torch.equal(y.flatten(), (torch.arange(9) > write).float())
    dv, = torch.autograd.grad(y[:, write].sum(), v)
    assert torch.equal(dv.flatten(), (torch.arange(9) < write).float())


def test_learned_gate_and_projection_gradients_preserve_state_dict():
    cfg = replace(resolve_run_spec(SPEC).model, d_model=32, ska_n_heads=2,
                  ska_rank=8, ska_precision="fp64", ska_norm_clip_c=8**0.5)
    torch.manual_seed(37)
    ref = SKABlock(cfg).double()
    test = SKABlock(replace(cfg, ska_readout_block_size=8)).double()
    test.load_state_dict(ref.state_dict(), strict=True)
    assert test.ska.readout_block_size == 8
    h = torch.randn(2, 19, 32, dtype=torch.float64, requires_grad=True)
    dy = torch.randn_like(h)
    y0, y1 = ref(h), test(h)
    torch.testing.assert_close(y1, y0, atol=1e-10, rtol=1e-10)
    g0 = torch.autograd.grad(y0, (h, *ref.parameters()), dy)
    g1 = torch.autograd.grad(y1, (h, *test.parameters()), dy)
    for a, b in zip(g0, g1):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("length,seed", [
    (129, 17),
    *[pytest.param(2048, seed, marks=pytest.mark.slow) for seed in (17, 43, 72)],
])
def test_matched_head_fp32_and_saved_storage(length, seed):
    inputs, dy = _inputs(length, torch.float32, B=1, H=1, rank=32, width=180, seed=seed)

    def record(size):
        storage = {}

        def pack(tensor):
            buf = tensor.untyped_storage()
            storage[buf.data_ptr()] = buf.nbytes()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            result = _forward_adjoint(inputs, dy, 1, size)
        return result, sum(storage.values())

    dense, before = record(0)
    blocked, after = record(64)
    assert after < before, (before, after)
    errors = [float((a - b).norm() / a.norm()) for a, b in zip(dense, blocked)]
    print(f"T={length} seed={seed} saved MiB {before / 2**20:.3f} -> {after / 2**20:.3f} "
          f"relative L2 [Y, dx, dq, dvbar] = {errors}")
    assert max(errors) < 2e-4


def test_legacy_spec_roundtrip_and_opt_in(tmp_path):
    spec = resolve_run_spec(SPEC)
    assert spec.model.ska_readout_block_size == 0
    flat = to_flat_dict(spec)
    flat["model"].pop("ska_readout_block_size")
    for name in ("ddp_no_sync", "ddp_gradient_as_bucket_view"):
        flat["runtime"].pop(name)
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(flat))
    with pytest.warns(DeprecationWarning, match="ska_readout_block_size"):
        assert load_materialized_spec(path) == spec
    fast = replace(spec, model=replace(spec.model, ska_readout_block_size=64),
                   runtime=replace(spec.runtime, ddp_no_sync=True,
                                   ddp_gradient_as_bucket_view=True))
    assert config_hash(fast.model) != config_hash(spec.model)
    assert group_id(fast) != group_id(spec) and run_id(fast) != run_id(spec)
    assert build_config(str(write_model_config(fast, tmp_path))) == fast.model
    from experimentation.training.train import parse_args
    for candidate, enabled in [(spec, False), (fast, True)]:
        args = parse_args(build_train_argv(candidate, tmp_path, world_size=64))
        assert args.ddp and args.ddp_no_sync is enabled
        assert args.ddp_gradient_as_bucket_view is enabled
        assert args.gradient_accumulation_steps == 2


def test_reject_ignored_or_invalid_options():
    spec = resolve_run_spec(SPEC)
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match="readout_block_size"):
            replace(spec.model, ska_readout_block_size=bad)
    with pytest.raises(ValueError, match="inverse_cholesky"):
        replace(spec.model, ska_inverse_cholesky=False, ska_readout_block_size=64)
    with pytest.raises(ValueError, match="ddp_no_sync"):
        replace(spec.runtime, ddp_no_sync="false")


def test_comparison_spec_preserves_the_training_recipe():
    base = resolve_run_spec(SPEC)
    candidate = resolve_run_spec(SPEC.with_name("ska-1p5b-matched-block64.yaml"))
    assert candidate == replace(
        base, name="ska-1p5b-matched-block64",
        model=replace(base.model, ska_readout_block_size=64),
        runtime=replace(base.runtime, ddp_no_sync=True, ddp_gradient_as_bucket_view=True))


@pytest.mark.gpu
def test_cuda_matched_geometry_under_bf16_autocast():
    # Use the actual SKA branch, including layer scaling, gate and projections.
    cfg = resolve_run_spec(SPEC).model
    torch.manual_seed(17)
    dense = SKABlock(cfg).cuda()
    blocked = SKABlock(replace(cfg, ska_readout_block_size=64)).cuda()
    blocked.load_state_dict(dense.state_dict())
    h = torch.randn(1, 2048, cfg.d_model, device="cuda", requires_grad=True)
    dy = torch.randn_like(h)

    def run(block):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = block(h)
        grads = torch.autograd.grad(y, (h, *block.parameters()), dy)
        return ((y - h).detach(), *grads)

    for a, b in zip(run(dense), run(blocked)):
        assert torch.isfinite(b).all()
        assert (a - b).norm() <= 1e-2 * a.norm() + 1e-7
