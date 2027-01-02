"""Use XLA_FLAGS=--xla_force_host_platform_device_count=2 for collective tests."""

import math
from functools import partial
from pathlib import Path
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine
import checkpoints as cp
import runner
from identities import PARAMS


@pytest.mark.parametrize("kind", ["ska", "mimo", "siso"])
def test_complete_64k_graph(kind):
    shapes, spec = cp.layout(kind)
    packed = cp.packed_layout(shapes, spec)
    assert sum(map(math.prod, packed.values())) == PARAMS[kind]
    decay = engine.decay_mask(shapes, spec)
    assert not decay[cp.embedding(kind)]
    assert all(not decay[k] for k in decay if "norm." in k or k.endswith("dt_bias"))
    arrays = {k: jax.ShapeDtypeStruct(s, jnp.float32) for k, s in packed.items()}
    ids = jax.ShapeDtypeStruct((1, 65536), jnp.int32)
    loss, grads = jax.eval_shape(
        jax.value_and_grad(partial(engine.objective, kind)), arrays, ids, ids
    )
    assert loss.shape == () and all(grads[k].shape == s for k, s in packed.items())


def test_ce_matches_full_value_and_adjoint():
    x = jax.random.normal(jax.random.key(5), (2, 32, 8))
    w = jax.random.normal(jax.random.key(11), (100, 8))
    y = jnp.arange(64).reshape(2, 32)

    def dense(a, b):
        z = engine.project(a, b)
        return -jnp.take_along_axis(jax.nn.log_softmax(z), y[..., None], axis=2).mean()

    a = jax.value_and_grad(dense, (0, 1))(x, w)
    b = jax.value_and_grad(lambda x, w: engine.ce(x, y, w, tile=8), (0, 1))(x, w)
    np.testing.assert_allclose(a[0], b[0], rtol=1e-5)
    for ref, got in zip(a[1], b[1]):
        assert np.linalg.norm(ref - got) / np.linalg.norm(ref) < 0.006


def test_update_with_partitioned_and_replicated_tensors():
    mesh = engine.device_mesh(jax.devices()[:2])
    shapes = {"matrix": (8, 4), "bias": (4,)}
    specs = engine.partition(shapes, mesh, threshold=16)
    if mesh.size == 2:
        assert "dp" in specs["matrix"] and "dp" not in specs["bias"]
    rng = np.random.default_rng(42)
    src = {k: rng.normal(size=shape).astype(np.float32) for k, shape in shapes.items()}
    x = rng.normal(size=(mesh.size, 3, 5, 8)).astype(np.float32)
    y = rng.normal(size=(mesh.size, 3, 5, 4)).astype(np.float32)

    def loss(p, a, b):
        return jnp.mean((a @ p["matrix"] + p["bias"] - b) ** 2)

    value, grads = jax.value_and_grad(loss)(src, x, y)
    norm = np.sqrt(sum(float((g * g).sum()) for g in grads.values()))
    w = {k: engine.place(mesh, specs)(k, a) for k, a in src.items()}
    f = engine.update_function(loss, mesh, specs, dict(matrix=True, bias=False))
    out, m, v, val, got_norm = f(
        w,
        engine.zeros_like_sharded(w),
        engine.zeros_like_sharded(w),
        x,
        y,
        np.int32(1),
        np.float32(0.01),
    )
    np.testing.assert_allclose(got_norm, norm, rtol=2e-5)
    np.testing.assert_allclose(val, value, rtol=1e-5)
    for k in src:
        clipped = grads[k] / (norm + 1e-6)
        np.testing.assert_allclose(m[k], 0.1 * clipped, atol=1e-6)
        np.testing.assert_allclose(v[k], 0.05 * clipped**2, atol=1e-6)
        ref = src[k] * (0.999 if k == "matrix" else 1) - 0.01 * clipped / (jnp.abs(clipped) + 1e-8)
        np.testing.assert_allclose(out[k], ref, atol=1.0e-6)


def test_shift_and_balanced_rank_split():
    rows = np.arange(16 * 8193).reshape(16, 8193)
    expected = rows[:, :-1].reshape(2, 8, -1).swapaxes(0, 1).reshape(8, -1)
    for length in [2048, 4096, 8192]:
        x, y = engine.batches(rows, 8, length, min_tokens=2048)
        assert x.shape[-2:] == (1, length)
        assert (x.reshape(8, -1) == expected).all() and (y - x == 1).all()


def test_conversion_and_resume_transaction(tmp_path):
    torch = pytest.importorskip("torch")
    import export

    d = {
        "embed.weight": torch.arange(12, dtype=torch.float32).reshape(4, 3),
        "first": torch.ones(3, dtype=torch.bfloat16),
        "last": torch.zeros(3),
    }
    shapes = {k: tuple(a.shape) for k, a in d.items()}
    spec = {"norm": ("first", "last")}
    d["lm_head.weight"] = d["embed.weight"]
    flat = export.normalize(d, "ska", shapes)
    path = tmp_path / "converted"
    cp.write_tree(path, dict(kind="ska"), dict(model=export.stack(flat, spec, shapes)))
    reread = cp.read_tree(path, "model", cp.packed_layout(shapes, spec))
    assert np.array_equal(reread["norm"], [[1, 1, 1], [0, 0, 0]])
    with pytest.raises(FileExistsError):
        cp.write_tree(path, {}, dict())
    with next(path.glob("*.npy")).open("ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError):
        cp.read_tree(path, "model", cp.packed_layout(shapes, spec))
    d["lm_head.weight"] = torch.zeros((4, 3))
    with pytest.raises(ValueError, match="tied"):
        export.normalize(d, "ska", shapes)
    with pytest.raises(FloatingPointError):
        cp.write_tree(tmp_path / "bad", {}, dict(model=[("nan", np.array([np.nan]))]))
    assert not (tmp_path / "bad").exists()


def test_no_temporal_padding_and_no_duplicate_outputs():
    mesh = engine.device_mesh(jax.devices()[:2])
    w = {"a": jnp.float32(2)}
    fn = runner.distributed(lambda w, x, y: x.sum(axis=1) * w["a"] - y[:, 0], mesh)
    x = np.arange(15).reshape(3, 5)
    actual = np.concatenate(list(runner.map_batches(fn, w, x, x, mesh, batch=2)))
    np.testing.assert_allclose(actual, 2 * x.sum(1) - x[:, 0])
    assert runner.hits(np.ones((2, 10)))["acc8"] == 0
