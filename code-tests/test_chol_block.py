"""Independent compact rank-k oracle, custom backward and real CUDA checks."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from koopman_lm.kernels import chol_block as block
from koopman_lm.kernels.chunk_stats import causal_normalize, symmetric_key_value
from koopman_lm.kernels.inverse_cholesky import (
    blocked_value_readout, ska_exact_inverse_cholesky as ska,
)

pytestmark = pytest.mark.correctness


def _compact(p, w, lag, rhs, transpose):
    """Appendix C.3 with explicit small S_i^-1 and triangular matrices.

    Deliberately different from the warp's rank-one updates of pending rows.
    Only for test oracles. Batch one matrix for every within-tile prefix.
    """
    n, size, r = rhs.shape
    dtype, device = rhs.dtype, rhs.device
    mask = torch.ones(size, size, dtype=dtype, device=device).tril(-1)
    u = lag.roll(-1, dims=1).mT[:, None] * mask[None, :, None]
    v = lag.mT[:, None] * mask[None, :, None]
    inv = torch.eye(size, device=device, dtype=dtype)
    rows, diags = [], []
    for row in u.unbind(-2):
        a = (inv @ row.unsqueeze(-1)).squeeze(-1)
        d_inv = (1 + (a * row).sum(-1)).rsqrt()
        qi = a * d_inv[..., None]
        inv = inv - qi.unsqueeze(-1) @ qi.unsqueeze(-2)
        rows.append(qi)
        diags.append(d_inv)
    coeff = torch.stack(rows, -2)
    tinv = torch.diag_embed(torch.stack(diags, -1)) - (coeff @ u.mT).tril(-1)
    op = w[:, None] + u @ v.mT
    j = tinv.mT @ tinv
    a = j @ (p[:, None] @ rhs[..., None])
    b = j @ ((op.mT if transpose else op) @ a)
    return tuple((p.mT[:, None] @ t).reshape(n, size, r) for t in (a, b))


def _inputs(length, dtype=torch.float64, batch=1, heads=1, width=9, seed=91):
    gen = torch.Generator().manual_seed(seed)
    z, q, gate, v, dy = [
        torch.randn(batch, length, heads, d, generator=gen, dtype=dtype)
        for d in (32, 32, 1, width, width)
    ]
    x, vbar = symmetric_key_value(causal_normalize(z, 32**0.5), gate.squeeze(-1).sigmoid(), v)
    return (x, causal_normalize(q, 32**0.5), vbar), dy


def _run(inputs, dy, size=0, readout=64, cuda=False):
    x, q, v = [t.detach().requires_grad_() for t in inputs]
    if not size or cuda:
        y = ska(x, q, v, 0.008, 1, readout_block_size=readout, chol_block_size=size)
    else:
        xk = block._hybrid(x, q, 0.008, size, _compact)
        y = blocked_value_readout(x, xk, v, readout)
    return (y.detach(), *torch.autograd.grad(y, (x, q, v), dy))


@pytest.mark.parametrize("size,length", [(4, 64), (4, 65), (8, 82), (16, 99)])
def test_compact_rank_k_and_reverse_prefix(size, length):
    inputs, dy = _inputs(length, batch=2, heads=2)
    # Only later queries are scored. All preceding writes, including the
    # predecessor of the first transported key, must still get gradients.
    dy[:, :64] = 0
    if length > 64:
        x = inputs[0]
        _, _, _, unsafe = block._boundary(
            block._tiles(x, size), block._tiles(block._previous(x), size), .008)
        assert not unsafe.any(), "the test must exercise compact updates"
    dense, actual = _run(inputs, dy, readout=0), _run(inputs, dy, size)
    for expected, result in zip(dense, actual):
        torch.testing.assert_close(result, expected, rtol=1e-8, atol=1e-9)
    if length > 64:
        assert actual[1][:, 63].norm() > 0


@pytest.mark.parametrize("stress", ["delayed", "duplicates", "low_rank", "near_zero"])
def test_safety_mask_is_local_and_preserves_other_heads(stress):
    inputs, dy = _inputs(137, torch.float32, heads=2)
    x = inputs[0]
    if stress == "delayed":
        x[:, :72, 0] = 0
    if stress == "duplicates":
        x[:, :, 0] = x[:, :1, 0].clone()
    if stress == "low_rank":
        x[:, :, 0, 8:] = 0
    if stress == "near_zero":
        x[:, :, 0] *= 1e-4
    _, _, _, mask = block._boundary(block._tiles(x, 8), block._tiles(block._previous(x), 8), .008)
    assert mask[0] and not mask.reshape(-1, 2)[:, 1].any()
    dense, actual = _run(inputs, dy), _run(inputs, dy, 8)
    for expected, result in zip(dense, actual):
        for h in range(2):
            a, b = expected[:, :, h], result[:, :, h]
            assert torch.isfinite(b).all()
            assert (a - b).norm() <= 2e-4 * a.norm() + 1e-7


def test_future_key_changes_do_not_leak_into_earlier_outputs():
    (x, q, _), _ = _inputs(102)
    y = block._hybrid(x, q, .008, 8, _compact)
    for start in (64, 67, 71, 72, 89):
        altered = x.clone()
        altered[:, start:] *= -2
        new = block._hybrid(altered, q, .008, 8, _compact)
        assert torch.equal(y[:, :start + 1], new[:, :start + 1])


def test_incompatible_inputs_do_not_silently_use_another_backend():
    inputs, _ = _inputs(75, torch.float32)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        ska(*inputs, .008, 1, chol_block_size=8)
    with pytest.raises(ValueError, match="K=1"):
        ska(*inputs, .008, 2, chol_block_size=8)
    with pytest.raises(ValueError, match="chol_block_size"):
        ska(*inputs, .008, 1, chol_block_size=5)


@pytest.mark.gpu
@pytest.mark.parametrize("size", [4, 8, 16])
def test_real_cuda_forward_and_adjoint(size):
    # Verify both directions directly, even if the model's guard would select
    # a different path. Check the last short block and a non-default stream.
    with torch.cuda.stream(torch.cuda.Stream()):
        inputs, dy = _inputs(117, torch.float32, batch=2, heads=2)
        x, q, v = [t.cuda() for t in inputs]
        p, w, u, mask = block._boundary(
            block._tiles(x, size), block._tiles(block._previous(x), size), .008)
        assert not mask.any()
        rhs = block._tiles(q[:, 64:], size).flatten(0, 2)
        kernel = block._extension().apply_block
        rows = sum(k + 1 for k in range(1, size))
        cache = rhs.new_full((len(rhs), rows, 32), float("nan"))
        with pytest.raises(RuntimeError, match="coefficient cache"):
            kernel(p, w, u, rhs, False, cache[:, :-1].contiguous())
        for trans in (False, True):
            if trans:
                rhs = torch.randn_like(rhs)
            actual = kernel(p, w, u, rhs, trans)
            cached = kernel(p, w, u, rhs, trans, cache)
            assert torch.isfinite(cache).all()
            for a, b in zip(actual, cached):
                assert torch.equal(a.view(torch.int32), b.view(torch.int32))
            expected = _compact(*(a.double() for a in (p, w, u, rhs)), trans)
            for a, b in zip(actual, expected):
                assert (a.double() - b).norm() < 2e-5 * b.norm()
        dense = _run((x, q, v), dy.cuda(), readout=0)
        for readout in (0, 64):
            actual = _run((x, q, v), dy.cuda(), size, readout, cuda=True)
            for a, b in zip(dense, actual):
                assert (a - b).norm() < 3e-4 * a.norm()


@pytest.mark.gpu
def test_cuda_matched_training_block():
    from experimentation.run.resolve import resolve_run_spec
    from koopman_lm.modules.seq.ska_block import SKABlock

    path = Path(__file__).resolve().parents[1] / "configs/runs/peer/ska-1p5b-matched.yaml"
    cfg = resolve_run_spec(path).model
    torch.manual_seed(17)
    ref = SKABlock(cfg).cuda()
    other = SKABlock(replace(cfg, ska_chol_block_size=8, ska_readout_block_size=64)).cuda()
    other.load_state_dict(ref.state_dict(), strict=True)
    h = torch.randn(1, 2048, cfg.d_model, device="cuda", requires_grad=True)
    dy = torch.randn_like(h)

    def run(model):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(h)
        return ((y - h).detach(), *torch.autograd.grad(y, (h, *model.parameters()), dy))

    for a, b in zip(run(ref), run(other)):
        assert torch.isfinite(b).all()
        assert (a - b).norm() <= 1e-2 * a.norm() + 1e-7


@pytest.mark.gpu
@pytest.mark.parametrize("seed", [17, 43, 72])
def test_cuda_matched_fp32_head(seed):
    inputs, dy = _inputs(2048, torch.float32, width=180, seed=seed)
    inputs = [a.cuda() for a in inputs]
    dy = dy.cuda()
    expected = _run(inputs, dy, readout=0)
    actual = _run(inputs, dy, 8, cuda=True)
    errors = [float((a - b).norm() / a.norm()) for a, b in zip(expected, actual)]
    print(f"FP32 T=2048 seed={seed} relative L2 [Y, dx, dq, dvbar] = {errors}")
    assert all(e < 3e-4 for e in errors)


def _old_fallback(x, q, size, kernel):
    """Full broadcast reference used by the original guarded path on any hit."""
    p, w, u, mask = block._boundary(
        block._tiles(x, size), block._tiles(block._previous(x), size), .008)
    assert mask.any()
    tail = block._BlockCore.apply(x, q, p, w, u, kernel, False)
    ref = block._reference(x, q, .008)
    mask = mask.view(x.shape[0], -1, x.shape[2], 1).repeat_interleave(size, 1)
    return torch.cat((ref[:, :64], torch.where(
        mask[:, :tail.shape[1]], ref[:, 64:], tail)), dim=1)


@pytest.mark.parametrize("size", [4, 8, 16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_selective_repair_matches_previous_forward_and_backward(size, device, monkeypatch):
    """Mixed samples, scattered time blocks, variable cutoffs and a partial tail."""
    from koopman_lm.kernels import inverse_cholesky as inv
    from koopman_lm.kernels.chol_stats import CholStats

    length = 64 + 4 * size + 3
    inputs, dy = _inputs(length, torch.float32, batch=2, heads=3)
    inputs = [a.to(device) for a in inputs]
    dy = dy.to(device)
    kernel = block._extension().apply_block if device == "cuda" else _compact
    original = block._boundary

    def forced(keys, prev, ridge, *, stage_mask=False):
        p, w, u, mask = original(keys, prev, ridge)
        assert not mask.any()
        forced = torch.zeros((2, 5, 3), dtype=torch.bool, device=device)
        forced[0, 0, 1] = forced[0, 3, 1] = True
        forced[1, 1, 2] = forced[1, 4, 0] = True
        mask = forced.flatten()
        result = block._stage_flags(mask) if stage_mask else mask
        return (*(t.masked_fill(mask[:, None, None], 0.) for t in (p, w, u)), result)

    monkeypatch.setattr(block, "_boundary", forced)
    factors = []
    factor = inv.prefix_inverse_factors

    def counted(g, **kwargs):
        factors.append(g.shape[0])
        return factor(g, **kwargs)

    monkeypatch.setattr(inv, "prefix_inverse_factors", counted)

    def run(old):
        x, q, v = [a.detach().requires_grad_() for a in inputs]
        xk = _old_fallback(x, q, size, kernel) if old else block._hybrid(x, q, .008, size, kernel)
        y = blocked_value_readout(x, xk, v, 64)
        return (y.detach(), *torch.autograd.grad(y, (x, q, v), dy))

    before = run(True)
    stats = CholStats()
    with stats.capture():
        after = run(False)
    assert stats == CholStats(4, 30, 1, 1)
    assert factors == [6 * length, 6 * 64 + 3 * size + 3]
    for a, b in zip(before, after):
        for sample in range(2):
            for head in range(3):
                expected, actual = a[sample, :, head], b[sample, :, head]
                assert (actual - expected).norm() <= 2e-4 * expected.norm() + 1e-7


def test_repair_only_solves_the_real_flagged_queries_at_matched_shape(monkeypatch):
    """Five late tiles out of 3,968 need 40 extra factorizations."""
    from koopman_lm.kernels import inverse_cholesky as inv
    from koopman_lm.kernels.chol_stats import CholStats

    (x, q, _), _ = _inputs(2048, torch.float32, batch=2, heads=8, width=1)
    mask = torch.zeros(2, 248, 8, dtype=torch.bool)
    mask[0, :5, 0] = True
    # Isolate the routing cost. No padded or clean query may be factored.
    monkeypatch.setattr(block, "_boundary", lambda *args, **kwargs: (
        None, None, torch.empty(0, 8, 32), block._stage_flags(mask.flatten())))
    sizes = []
    factor = inv.prefix_inverse_factors

    def counted(g, **kwargs):
        sizes.append(g.shape[0])
        return factor(g, **kwargs)

    monkeypatch.setattr(inv, "prefix_inverse_factors", counted)
    stats = CholStats()
    with stats.capture():
        y = block._hybrid(x, q, .008, 8, lambda p, w, u, rhs, t: (rhs, rhs))
    assert stats == CholStats(5, 3968, 1, 1)
    assert sizes == [1024 + 40]
    assert torch.equal(y[1, 64:], q[1, 64:])
    assert torch.equal(y[0, 64:, 1:], q[0, 64:, 1:])
    assert torch.equal(y[0, 104:, 0], q[0, 104:, 0])
    expected = block._reference(x[:1, :104, :1], q[:1, :104, :1], .008)
    torch.testing.assert_close(y[:1, :104, :1], expected, atol=2e-5, rtol=2e-5)


def test_no_fallback_count_or_repair_for_short_prefixes(monkeypatch):
    from koopman_lm.kernels.chol_stats import CholStats

    (x, q, _), _ = _inputs(128)
    monkeypatch.setattr(block, "_repair", lambda *args: pytest.fail("unexpected repair"))
    stats = CholStats()
    with stats.capture():
        block._hybrid(x[:, :64], q[:, :64], .008, 8, _compact)
        assert stats == CholStats()
        block._hybrid(x, q, .008, 8, _compact)
    assert stats == CholStats(0, 8, 0, 1)


@pytest.mark.parametrize("size", [4, 8, 16])
def test_mask_order_and_cache_lifetime(size, monkeypatch):
    (x, q, _), _ = _inputs(99, torch.float32, batch=2, heads=2)
    log = []

    def stage(mask):
        log.append("copy")

        def read():
            log.append("read")
            return mask

        return read

    def kernel(p, w, u, rhs, transpose, cache=None):
        log.append(("adjoint" if transpose else "forward", cache is not None))
        if cache is not None:
            assert cache.shape == (len(rhs), sum(k + 1 for k in range(1, size)), 32)
            assert cache.dtype == torch.float32
            if transpose:
                assert (cache == 17).all()
            else:
                cache.fill_(17)
        return _compact(p, w, u, rhs, transpose)

    monkeypatch.setattr(block, "_stage_flags", stage)
    x.requires_grad_()
    with torch.no_grad():
        block._hybrid(x, q, .008, size, kernel, cache_coefficients=True)
    assert log == ["copy", ("forward", False), "read"]
    log.clear()
    y = block._hybrid(x, q, .008, size, kernel, cache_coefficients=True)
    y.sum().backward()
    assert log == ["copy", ("forward", True), "read", ("adjoint", True)]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("retry", [False, True])
def test_overlapped_jitter_bitwise(device, retry):
    from koopman_lm.kernels.inverse_cholesky import prefix_inverse_factors

    a = torch.randn(17, 32, 32, generator=torch.Generator().manual_seed(17)).to(device)
    grams = a @ a.mT + .008 * torch.eye(32, device=device)
    if retry:
        grams[1] = torch.eye(32, device=device)
        grams[1, -1, -1] = -1e-5
    expected = prefix_inverse_factors(grams)
    actual = prefix_inverse_factors(grams, overlap=True)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bitwise_verifier_rejects_signed_zero_single_bits_and_nonfinite(dtype):
    from scripts.check_chol_bitwise import identical

    original = torch.tensor([0., 1.], dtype=dtype)
    identical("unchanged", original, original.clone())
    for i in (0, 1):
        changed = original.clone()
        if i == 0:
            changed[0] = -0.
        else:
            changed.view(torch.uint8)[original.element_size()] ^= 1
        with pytest.raises(AssertionError, match="1/2 elements"):
            identical("mismatch", original, changed)
    for bad in (float("nan"), float("inf")):
        t = torch.tensor(bad, dtype=dtype)
        with pytest.raises(AssertionError, match="nonfinite"):
            identical("nonfinite", t, t)
