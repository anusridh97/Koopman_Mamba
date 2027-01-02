"""Numerical contracts for the JAX port. CPU tests have no accelerator dependencies."""

import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
torch = pytest.importorskip("torch")

if __package__:
    from . import ska
else:
    import ska


def _values_and_grads(fn, args, upstream):
    def loss(*variables):
        value = fn(*variables)
        return jnp.sum(value * upstream), value

    return jax.jit(jax.value_and_grad(loss, argnums=tuple(range(len(args))), has_aux=True))(
        *(jnp.asarray(a.detach().numpy()) for a in args)
    )


def _relative(ref, val):
    ref = ref.detach().numpy()
    return np.linalg.norm(np.asarray(val) - ref) / np.linalg.norm(ref)


@pytest.mark.parametrize("rank,rows,block,scale", [(8, 48, 16, 0.12), (32, 256, 128, 0.5)])
def test_exact_matches_training_forward_and_reverse(rank, rows, block, scale):
    from koopman_lm.kernels.inverse_cholesky import ska_exact_inverse_cholesky

    torch.manual_seed(192)
    args = [(torch.randn(1, rows, 2, d) * scale).requires_grad_() for d in (rank, rank, 12)]
    y = ska_exact_inverse_cholesky(*args, 0.008, 1)
    dy = torch.randn_like(y)
    ref = torch.autograd.grad(y, args, dy)
    (_, got), grads = _values_and_grads(
        lambda *xs: ska.ska_core(*xs, block), args, jnp.asarray(dy.numpy())
    )
    err = [_relative(a, b) for a, b in zip([y, *ref], [got, *grads])]
    print("SKA relative L2, output/key/query/value", err)
    assert max(err) < 0.001
    # The final value and key cannot affect even the final read.
    assert not np.any(np.asarray(grads[2])[:, -1])
    assert not np.any(np.asarray(grads[0])[:, -1])


def test_mamba2_chunkwise_vs_serial():
    torch.manual_seed(243)
    batch, rows, heads, dim, rank = 2, 48, 3, 5, 8
    x = torch.randn(batch, rows, heads, dim)
    dt = torch.rand(batch, rows, heads) * 0.5
    a = -torch.rand(heads)
    b, c = [torch.randn(batch, rows, rank) for _ in range(2)]
    skip = torch.randn(heads)
    args = [v.requires_grad_() for v in (x, dt, a, b, c, skip)]
    state = torch.zeros((batch, heads, rank, dim))
    out = []
    for i in range(rows):
        state = (
            state * torch.exp(a * dt[:, i])[..., None, None]
            + b[:, i, None, :, None] * (dt[:, i, :, None] * x[:, i])[:, :, None, :]
        )
        out.append(torch.einsum("bhnp,bn->bhp", state, c[:, i]) + skip[:, None] * x[:, i])
    y = torch.stack(out, dim=1)
    dy = torch.randn_like(y)
    ref = torch.autograd.grad(y, args, dy)
    for bf16, limit in [(False, 1e-5), (True, 0.015)]:
        (_, got), grads = _values_and_grads(
            lambda *xs: ska.mamba2_ssd(*xs, block=16, bf16=bf16), args, jnp.asarray(dy.numpy())
        )
        err = [_relative(a, b) for a, b in zip([y, *ref], [got, *grads])]
        print("SSD", bf16, "relative L2, output/x/dt/A/B/C/D", err)
        assert max(err) < limit


def test_full_shape_trace():
    sizes = ska.ska_shapes()
    assert sum(map(math.prod, sizes.values())) == 1_501_551_805
    spec = ska.ska_pack_spec()
    names = [key for keys in spec.values() for key in keys]
    assert len(set(names)) == len(names)
    assert set(sizes) - set(names) == {"embed.weight", "norm_f.weight"}
    packed = {k: (len(ns), *sizes[ns[0]]) for k, ns in spec.items()}
    packed.update({k: sizes[k] for k in ("embed.weight", "norm_f.weight")})
    shape = jax.ShapeDtypeStruct
    ids = shape((1, 8192), jnp.int32)
    for layout in (sizes, packed):
        w = {k: shape(s, jnp.float32) for k, s in layout.items()}
        assert jax.eval_shape(ska.ska_hidden, w, ids).shape == (1, 8192, 1440)

    def loss(w, ids):
        return jnp.mean(ska.ska_hidden(w, ids))

    grad = jax.eval_shape(jax.grad(loss), w, ids)
    assert {k: v.shape for k, v in grad.items()} == packed
    for mode in ("ska", "mamba", "both", "last2"):
        out = jax.eval_shape(lambda w, x: ska.ska_hidden(w, x, reset=mode, remat=False), w, ids)
        assert out.shape == (1, 8192, 1440)


def test_ska_projections_clip_and_causal_tail():
    from koopman_lm.modules.seq.ska import SKAModule

    torch.manual_seed(347)
    module = SKAModule(
        d_model=24,
        n_heads=2,
        rank=32,
        power_K=1,
        inverse_cholesky=True,
        gamma_value=1.05,
        ridge_eps=0.008,
        layerscale_init=0.1,
        norm_clip_c=math.sqrt(32),
        backend="pytorch",
    )
    with torch.no_grad():
        module.beta_proj.weight.normal_(0, 0.1)
    p = {k: jnp.asarray(v.detach().numpy()) for k, v in module.named_parameters()}
    x = torch.randn(1, 48, 24) * 1.5
    ref = module(x)
    fn = jax.jit(lambda u: ska._ska(u, p, 16, jnp.float32))
    got = fn(x.numpy())
    error = _relative(ref, got)
    print("SKA mixer relative L2", error)
    assert error < 0.001
    x[:, 22:] *= -1.0
    modified = fn(x.numpy())
    np.testing.assert_array_equal(got[:, :22], modified[:, :22])
    assert not np.allclose(got[:, 22:], modified[:, 22:])


def test_parallel_layer_match_and_resets():
    """A full scaled-down layer, including causal convolution, gating and SwiGLU."""
    import torch.nn.functional as f
    from koopman_lm.modules.seq.ska import SKAModule

    torch.manual_seed(898)
    d, heads, width, rank = 12, 3, 8, 5
    inner = heads * width
    channels = inner + 2 * rank

    def rand(*shape):
        return torch.randn(*shape) * 0.12

    m = {
        "in_proj.weight": rand(inner + channels + heads, d),
        "conv1d.weight": rand(channels, 1, 4),
        "conv1d.bias": rand(channels),
        "dt_bias": rand(heads),
        "A_log": rand(heads),
        "D": rand(heads),
        "norm.weight": torch.ones(inner),
        "out_proj.weight": rand(d, inner),
    }
    module = SKAModule(
        d_model=d,
        n_heads=2,
        rank=32,
        power_K=1,
        inverse_cholesky=True,
        gamma_value=1.05,
        ridge_eps=0.008,
        layerscale_init=0.1,
        norm_clip_c=math.sqrt(32),
        backend="pytorch",
    )
    p = {"seq.mamba.mamba." + k: v for k, v in m.items()}
    p.update({"seq.ska.ska." + k: v for k, v in module.named_parameters()})
    p.update(
        {
            "seq.ska.norm.weight": torch.ones(d),
            "seq.mamba.norm.weight": torch.ones(d),
            "mlp.norm.weight": torch.ones(d),
            "mlp.w1.weight": rand(20, d),
            "mlp.w2.weight": rand(20, d),
            "mlp.w3.weight": rand(d, 20),
        }
    )
    params = {k: jnp.asarray(v.detach().numpy()) for k, v in p.items()}
    inputs = torch.randn(2, 32, d)

    def rms(x):
        return f.rms_norm(x, (x.shape[-1],), eps=1e-5)

    u = rms(inputs)
    z, raw, dt = f.linear(u, m["in_proj.weight"]).split((inner, channels, heads), dim=-1)
    xbc = f.silu(
        f.conv1d(
            raw.transpose(1, 2), m["conv1d.weight"], m["conv1d.bias"], padding=3, groups=channels
        )[:, :, :-3]
    ).transpose(1, 2)
    v, b, c = xbc.split((inner, rank, rank), dim=-1)
    dt = f.softplus(dt + m["dt_bias"])
    state = torch.zeros(2, heads, rank, width)
    mixed = []
    for t in range(32):
        s = dt[:, t, :, None, None]
        u_t = v[:, t].reshape(2, heads, width)
        state = (
            state * torch.exp(-m["A_log"].exp()[:, None, None] * s)
            + s * b[:, t, None, :, None] * u_t[:, :, None, :]
        )
        mixed.append(torch.einsum("bhij,bi->bhj", state, c[:, t]) + m["D"][:, None] * u_t)
    gated = rms(torch.stack(mixed, dim=1).reshape(z.shape) * f.silu(z))
    h = inputs + f.linear(gated, m["out_proj.weight"]) + module(u)
    ff = f.silu(f.linear(rms(h), p["mlp.w1.weight"])) * f.linear(rms(h), p["mlp.w2.weight"])
    ref = h + f.linear(ff, p["mlp.w3.weight"])
    arr = jnp.asarray(inputs.numpy())
    call = jax.jit(lambda p, x, r: ska._layer(x, p, 16, r, 16, jnp.float32), static_argnums=2)
    got = call(params, arr, "none")
    assert _relative(ref, got) < 0.0003
    reset = call(params, arr, "both")
    np.testing.assert_allclose(
        reset[:, 16:], call(params, arr[:, 16:], "none"), rtol=2e-5, atol=2e-5
    )
    assert not np.allclose(reset[:, 16:], got[:, 16:])
