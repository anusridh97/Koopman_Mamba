"""Exact FP32 parity and isolation checks for the SKA inference optimization."""

import pytest
import torch

import ska_eval
from koopman_lm.kernels import inverse_cholesky as inv


def inputs(b, t):
    gen = torch.Generator().manual_seed(83 + t)
    # Include zero, repeated and anisotropic keys, with different histories in a batch.
    x = torch.randn(b, t, 8, 32, generator=gen).mul_(0.1)
    x[0, ::2].zero_()
    x[0, :, 0, 1:] = x[0, :, 0, :1].clone()
    q = torch.randn(x.shape, generator=gen)
    v = torch.randn(b, t, 8, 180, generator=gen)
    return x, q, v


def call(x, q, v, block=64):
    return inv.ska_exact_inverse_cholesky(x, q, v, 0.008, 1, readout_block_size=block)


@pytest.mark.parametrize("b,t", [(1, 1), (2, 2), (3, 33), (2, 64), (2, 67), (1, 256)])
@torch.no_grad()
def test_prefix_parity(b, t):
    x, q, v = inputs(b, t)
    g, m, *_ = inv.exact_stats(x, x, q, v, 0.008, materialize_cv=False)
    got = ska_eval._prefix(x, lagged=False)
    eye = torch.eye(32)
    got.add_(0.008 * eye).add_(1e-4 * eye)
    assert torch.equal(got.view(torch.int32), g.view(torch.int32))
    assert torch.equal(ska_eval._prefix(x, lagged=True).view(torch.int32), m.view(torch.int32))
    reference = call(x, q, v)
    fast = ska_eval._forward(x, q, v, 0.008, 64)
    assert torch.equal(reference.view(torch.int32), fast.view(torch.int32))


@torch.no_grad()
def test_one_guard_per_layout_no_output_caching():
    args = inputs(2, 65)
    golden = call(*args)
    native = inv.ska_exact_inverse_cholesky
    memo, stats = {}, {}
    with ska_eval.optimized_ska(True, stats, memo):
        assert torch.equal(golden, call(*args))
    assert inv.ska_exact_inverse_cholesky is native
    changed = (args[0], -args[1], args[2])
    expected = call(*changed)
    stats2 = {}
    with ska_eval.optimized_ska(True, stats2, memo):
        assert torch.equal(expected, call(*changed))
        assert torch.equal(call(*args), golden)
    assert stats == {"ska_parity_checks": 1, "ska_reference_calls": 1}
    assert stats2 == {"ska_optimized_calls": 2}
    assert list(memo.values()) == [True]


@pytest.mark.parametrize("failure", ["mismatch", "oom"])
@torch.no_grad()
def test_failed_guard_returns_native(monkeypatch, failure):
    args = inputs(1, 19)
    expected = call(*args)
    count = 0

    def bad(*a):
        nonlocal count
        count += 1
        if failure == "oom":
            raise torch.cuda.OutOfMemoryError()
        return expected + 1

    monkeypatch.setattr(ska_eval, "_forward", bad)
    stats = {}
    with ska_eval.optimized_ska(True, stats, {}):
        for _ in range(2):
            assert torch.equal(call(*args), expected)
    assert count == 1 and stats["ska_parity_fallbacks"] == 1


def test_training_dense_and_failure_restore():
    args = inputs(1, 8)
    native = inv.ska_exact_inverse_cholesky
    stats = {}
    with pytest.raises(RuntimeError, match="interrupted"):
        with ska_eval.optimized_ska(True, stats, {}):
            x = args[0].requires_grad_()
            call(*args).sum().backward()
            assert torch.isfinite(x.grad).all()
            with torch.no_grad():
                call(*args, block=0)
            raise RuntimeError("interrupted")
    assert not stats
    assert inv.ska_exact_inverse_cholesky is native
