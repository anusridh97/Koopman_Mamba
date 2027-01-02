"""Single-host TPU optimizer, explicit sharding and bounded-memory vocabulary loss.

Master parameters, first/second moments and reduced gradients are partitioned.
Gather parameters once outside the microbatch scan. Reduce-scatter the gradient
once after the final microbatch. Keep small vectors replicated.
"""

import math
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from checkpoints import embedding


def hidden(kind, weights, x, *, remat=True, reset="none", block=128):
    if kind == "ska":
        from ska import ska_hidden

        return ska_hidden(weights, x, block=block, remat=remat, reset=reset)
    if reset != "none":
        raise ValueError("selective branch resets only apply to Koopman")
    from mamba3 import mamba3_hidden

    return mamba3_hidden(weights, x, block=block, remat=remat)


def project(h, table):
    # Match CUDA autocast at the LM head, including ties in greedy decoding.
    logits = jnp.matmul(
        h.astype(jnp.bfloat16), table.T.astype(jnp.bfloat16), preferred_element_type=jnp.float32
    )
    return logits.astype(jnp.bfloat16).astype(jnp.float32)


def ce(h, y, table, *, tile=512):
    """Mean next-token NLL without ever producing a full [B,T,V] tensor."""

    def body(total, pair):
        rows, targets = pair
        z = project(rows, table)
        correct = jnp.take_along_axis(z, targets[:, None], axis=1)[:, 0]
        return total + jnp.sum(jax.nn.logsumexp(z, axis=-1) - correct), None

    tile = min(tile, y.size)
    if y.size % tile:
        raise ValueError("choose a vocabulary row tile dividing the token count")
    pairs = h.reshape(-1, tile, h.shape[-1]), y.reshape(-1, tile)
    total, _ = lax.scan(jax.checkpoint(body, prevent_cse=False), jnp.float32(0), pairs)
    return total / y.size


def objective(kind, w, x, y, *, block=128, tile=512):
    h = hidden(kind, w, x, block=block)
    return ce(h, y, w[embedding(kind)], tile=tile)


def decay_mask(shapes, stacks):
    # Use the original per-layer dimensionality before stacking vectors.
    from checkpoints import packed_layout

    skip = {
        "bias",
        "A_log",
        "D",
        "dt_bias",
        "lift_v",
        "lift_g",
        "A_raw",
        "s",
        "theta",
        "gamma",
        "omega",
        "eta",
        "eta_raw",
        "ssn_gamma",
        "layerscale_gate",
        "short_conv_gate",
    }

    def decay(n):
        return (
            len(shapes[n]) >= 2
            and n.rsplit(".", 1)[-1] not in skip
            and n not in ("embed.weight", "backbone.embedding.weight")
        )

    return {key: decay(stacks.get(key, (key,))[0]) for key in packed_layout(shapes, stacks)}


def device_mesh(devices):
    if jax.process_count() != 1 or not devices:
        raise ValueError("use one host with all selected devices addressable")
    return Mesh(np.asarray(devices), ("dp",))


def partition(shapes, mesh, *, threshold=65536):
    n = mesh.size
    result = {}
    for k, shape in shapes.items():
        # Prefer a large feature dimension over a short layer stack.
        choices = [i for i, v in enumerate(shape) if v % n == 0 and v >= n]
        if math.prod(shape) < threshold or not choices or n == 1:
            result[k] = P()
            continue
        axis = max(choices, key=lambda i: shape[i])
        result[k] = P(*([None] * axis + ["dp"]))
    return result


def place(mesh, specs):
    return lambda name, x: jax.device_put(x, NamedSharding(mesh, specs[name]))


def zeros_like_sharded(weights):
    # Avoid large host-side zeros and prevent aliasing of donated buffers.
    return jax.tree.map(
        lambda w: jax.device_put(jnp.zeros(w.shape, jnp.float32, device=w.sharding), w.sharding),
        weights,
    )


def update_function(loss, mesh, specs, decay, *, donate=True):
    """Return a compiled global AdamW step on [device, accumulation, B, T]."""
    parts = {k: (s.index("dp") if "dp" in s else None) for k, s in specs.items()}

    def gather(k, v):
        axis = parts[k]
        return v if axis is None else lax.all_gather(v, "dp", axis=axis, tiled=True)

    def reduce(k, g):
        axis = parts[k]
        if axis is None:
            return lax.pmean(g, "dp")
        return lax.psum_scatter(g, "dp", scatter_dimension=axis, tiled=True) / mesh.size

    @partial(
        jax.shard_map,
        mesh=mesh,
        check_vma=False,
        in_specs=(specs, specs, specs, P("dp"), P("dp"), P(), P()),
        out_specs=(specs, specs, specs, P(), P()),
    )
    def step(shards, m, v, xb, yb, t, lr):
        params = {k: gather(k, a) for k, a in shards.items()}

        def micro(g, xy):
            value, grad = jax.value_and_grad(loss)(params, *xy)
            return jax.tree.map(jnp.add, g, grad), value

        zero = jax.tree.map(jnp.zeros_like, params)
        sums, losses = lax.scan(micro, zero, (xb[0], yb[0]))
        grad = {k: reduce(k, a / xb.shape[1]) for k, a in sums.items()}
        sq = sum(jnp.sum(a * a) / (mesh.size if parts[k] is None else 1) for k, a in grad.items())
        norm = jnp.sqrt(lax.psum(sq, "dp"))
        clip = jnp.minimum(1.0, 1.0 / (norm + 1.0e-6))
        mu, nu, out = {}, {}, {}
        bc1, bc2 = 1.0 - 0.9**t, 1.0 - 0.95**t
        for k, p in shards.items():
            g = grad[k] * clip
            mu[k] = 0.9 * m[k] + 0.1 * g
            nu[k] = 0.95 * v[k] + 0.05 * g * g
            direction = (mu[k] / bc1) / (jnp.sqrt(nu[k] / bc2) + 1e-8)
            out[k] = p - lr * (direction + (0.1 * p if decay[k] else 0.0))
        return out, mu, nu, lax.pmean(losses.mean(), "dp"), norm

    return jax.jit(step, donate_argnums=(0, 1, 2) if donate else ())


def batches(rows, devices, length, min_tokens=8192):
    # Match the CUDA rank-strided set of records. Split inputs and labels
    # independently so no labels disappear at context reset boundaries.
    n = rows.shape[1] - 1
    per_rank = rows.shape[0] * n // devices
    if rows.shape[0] % devices or n % length:
        raise ValueError("invalid device count or sequence length")
    batch = max(length, min_tokens) // length
    if not batch or per_rank % (length * batch):
        raise ValueError("microbatch token count must divide local training tokens")

    def split(a):
        return (
            a.reshape(-1, devices, n)
            .swapaxes(0, 1)
            .reshape(devices, -1, batch, length)
            .astype(np.int32)
        )

    return split(rows[:, :-1]), split(rows[:, 1:])
