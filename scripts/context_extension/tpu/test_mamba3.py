"""CPU numerical oracles for the JAX Mamba-3 post-training implementation."""

import math
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
torch = pytest.importorskip("torch")
import torch.nn.functional as F

if __package__:
    from . import mamba3 as m
else:
    import mamba3 as m


def _sample(r):
    rng = np.random.default_rng(17 + r)
    b, l, d, h, n, p, f = 2, 16, 12, 2, 8, 6, 14

    def rand(*shape):
        return rng.normal(size=shape).astype(np.float32)

    size = 2 * h * p + 2 * r * n + 3 * h + n // 4
    w = {
        "mixer.dt_bias": rand(h) - 1.0,
        "mixer.D": rand(h),
        "mixer.B_norm.weight": rand(n),
        "mixer.C_norm.weight": rand(n),
        "mixer.B_bias": rand(h, r, n),
        "mixer.C_bias": rand(h, r, n),
        "mixer.in_proj.weight": 0.2 * rand(size, d),
        "mixer.out_proj.weight": 0.2 * rand(d, h * p),
        "mlp.fc1.weight": 0.2 * rand(2 * f, d),
        "mlp.fc2.weight": 0.2 * rand(d, f),
        "norm.weight": rand(d),
        "norm2.weight": rand(d),
    }
    if r > 1:
        w.update({f"mixer.mimo_{s}": rand(h, r, p) for s in "xzo"})
    return w, rand(b, l, d), rand(b, l, d)


def _reference(w, u):
    """Token-serial PyTorch recurrence with explicit previous-write state."""
    b, l, _ = u.shape
    h, r, n = w["mixer.B_bias"].shape
    hp = w["mixer.out_proj.weight"].shape[-1]
    p = hp // h

    def norm(x, key):
        return F.rms_norm(x, (x.shape[-1],), w[key + ".weight"], eps=1e-5)

    v = F.linear(norm(u, "norm"), w["mixer.in_proj.weight"])
    z, x, k, q, dt, a, g, theta = torch.split(v, [hp, hp, r * n, r * n, h, h, h, n // 4], -1)
    dt = F.softplus(dt + w["mixer.dt_bias"])
    a = -(a.clamp_min(0) + (1 - a.clamp_max(0)).reciprocal()).clamp_min(1e-4)
    k = norm(k.reshape(b, l, r, n), "mixer.B_norm")[:, :, None] + w["mixer.B_bias"]
    q = norm(q.reshape(b, l, r, n), "mixer.C_norm")[:, :, None] + w["mixer.C_bias"]
    x = x.reshape(b, l, h, 1, p) * w.get("mixer.mimo_x", 1.0)
    z = z.reshape(b, l, h, 1, p) * w.get("mixer.mimo_z", 1.0)
    g = g.sigmoid()

    # Native SISO rotates neighboring coordinates of the first half. MIMO
    # pairs corresponding coordinates of the first and third quarters.
    if r == 1:
        left = torch.arange(0, n // 2, 2)
        right = left + 1
    else:
        left = torch.arange(n // 4)
        right = left + n // 2

    def rotate(x, phase):
        cos = phase.cos().unsqueeze(2)
        sin = phase.sin().unsqueeze(2)
        y = x.clone()
        y[..., left] = x[..., left] * cos - x[..., right] * sin
        y[..., right] = x[..., left] * sin + x[..., right] * cos
        return y

    last = state = torch.zeros(b, h, n, p)
    phase = torch.zeros(b, h, n // 4)
    outputs = []
    for i in range(l):
        t = dt[:, i]
        phase = phase + theta[:, i].tanh()[:, None, :] * math.pi * t.unsqueeze(-1)
        key, query = rotate(k[:, i], phase), rotate(q[:, i], phase)
        update = key.transpose(-1, -2) @ x[:, i]
        decay = torch.exp(a[:, i] * t)[..., None, None]
        prior = (t * (1 - g[:, i]))[..., None, None]
        current = (t * g[:, i])[..., None, None]
        state = decay * (state + prior * last) + current * update
        last = update
        y = (query @ state + x[:, i] * w["mixer.D"][None, :, None, None]) * F.silu(z[:, i])
        outputs.append((y * w.get("mixer.mimo_o", 1.0)).sum(2))
    mixed = torch.stack(outputs, 1).reshape(b, l, hp)
    residual = u + F.linear(mixed, w["mixer.out_proj.weight"])
    left, right = F.linear(norm(residual, "norm2"), w["mlp.fc1.weight"]).chunk(2, -1)
    return residual + F.linear(left * F.silu(right), w["mlp.fc2.weight"])


@pytest.mark.parametrize("rank", [1, 4])
def test_mamba3_blockwise_forward_and_gradients(rank):
    w, x, cot = _sample(rank)
    tw = {name: torch.tensor(arr, requires_grad=True) for name, arr in w.items()}
    tx = torch.tensor(x, requires_grad=True)
    ref = _reference(tw, tx)
    (ref * torch.tensor(cot)).sum().backward()

    def target(params, inputs):
        y = m._layer(params, inputs, 4 * rank, True, jnp.float32)
        return (y * jnp.asarray(cot)).sum(), y

    (_, actual), (dw, dx) = jax.jit(jax.value_and_grad(target, argnums=(0, 1), has_aux=True))(w, x)
    np.testing.assert_allclose(actual, ref.detach(), rtol=5e-5, atol=3e-5)
    np.testing.assert_allclose(dx, tx.grad, rtol=3e-4, atol=2e-4)
    for key in w:
        np.testing.assert_allclose(dw[key], tw[key].grad, rtol=3e-4, atol=2e-4, err_msg=key)


@pytest.mark.parametrize("rank", [1, 4])
def test_mamba3_no_cross_boundary_leakage(rank):
    w, x, _ = _sample(rank)
    # Change the very first input of tile 2. Its left contribution changes
    # the augmented state after tile 1, never outputs on or before that split.
    alt = x.copy()
    alt[:, 4:] = -alt[:, 4:]
    run = jax.jit(lambda p, t: m._layer(p, t, 4 * rank, False, jnp.bfloat16))
    y = np.asarray(run(w, x))
    np.testing.assert_array_equal(y[:, :4], np.asarray(run(w, alt))[:, :4])
    ref = _reference({k: torch.tensor(v) for k, v in w.items()}, torch.tensor(x)).numpy()
    assert np.linalg.norm(y - ref) / np.linalg.norm(ref) < 0.04


@pytest.mark.parametrize("kind,count", [("mimo", 1497082880), ("siso", 1494723584)])
def test_mamba3_release_shapes(kind, count):
    shapes = m.mamba3_shapes(kind)
    assert sum(math.prod(v) for v in shapes.values()) == count
    ids = jax.ShapeDtypeStruct((1, 2048), jnp.int32)
    arrays = {k: jax.ShapeDtypeStruct(v, jnp.float32) for k, v in shapes.items()}
    assert jax.eval_shape(m.mamba3_hidden, arrays, ids).shape == (1, 2048, 2048)
    for name, keys in m.mamba3_pack_spec(kind).items():
        shape = shapes[keys[0]]
        for key in keys:
            assert arrays.pop(key).shape == shape
        arrays[name] = jax.ShapeDtypeStruct((len(keys), *shape), jnp.float32)
    assert jax.eval_shape(m.mamba3_hidden, arrays, ids).shape == (1, 2048, 2048)


def test_hierarchical_adjoint_preserves_boundaries():
    def target(inputs, remat):
        def body(state, row):
            state = state * 0.999 + row[0]
            return state, 2 * state

        last, values = m._tile_scan(body, jnp.zeros((2,)), (inputs,), remat)
        return last.sum(), values

    x = jnp.ones((512, 2))
    differentiate = jax.value_and_grad(target, has_aux=True)
    (value, values), grad = differentiate(x, True)
    (expected, expected_values), expected_grad = differentiate(x, False)
    np.testing.assert_allclose(value, expected)
    np.testing.assert_allclose(values, expected_values)
    np.testing.assert_allclose(grad, expected_grad)
    assert float(grad[0, 0]) > 0.5


def test_long_layer_replay_adjoint():
    def target(coeffs, x, remat):
        def layer(h, params):
            return h * params["scale"] + 1.0, None

        return m._layer_scan(layer, x, {"scale": coeffs}, remat).mean()

    args = (jnp.linspace(0.9, 1.1, 24), jnp.ones((1, 32768, 1)))
    differentiate = jax.jit(jax.value_and_grad(target, (0, 1)), static_argnums=2)
    out, grads = differentiate(*args, True)
    ref, expected = differentiate(*args, False)
    np.testing.assert_allclose(out, ref)
    for a, b in zip(grads, expected):
        np.testing.assert_allclose(a, b, rtol=1e-5)
