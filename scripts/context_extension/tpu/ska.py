"""Matched 1.5B Koopman/Mamba-2, in JAX. No CUDA or PyTorch dependency.

The 43 layers are a 13-layer trunk followed by ten (parallel, plain, plain)
triples. Two scans bound compilation size. Stack layer shards at import time
via ska_pack_spec() to avoid a second parameter copy in the compiled step.
Blocks are computational tiles only. Neither memory is reset at tile edges.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax


def _shapes(parallel):
    # Prefixes relative to a layer, including the wrapper at parallel sites.
    m = "seq.mamba." if parallel else "seq."
    sizes = {
        m + "norm.weight": (1440,),
        m + "mamba.in_proj.weight": (6061, 1440),
        m + "mamba.conv1d.weight": (3136, 1, 4),
        m + "mamba.conv1d.bias": (3136,),
        m + "mamba.dt_bias": (45,),
        m + "mamba.A_log": (45,),
        m + "mamba.D": (45,),
        m + "mamba.norm.weight": (2880,),
        m + "mamba.out_proj.weight": (1440, 2880),
        "mlp.norm.weight": (1440,),
        "mlp.w1.weight": (3840, 1440),
        "mlp.w2.weight": (3840, 1440),
        "mlp.w3.weight": (1440, 3840),
    }
    if parallel:
        sizes.update(
            {
                "seq.ska.norm.weight": (1440,),
                "seq.ska.ska.key_proj.weight": (256, 1440),
                "seq.ska.ska.query_proj.weight": (256, 1440),
                "seq.ska.ska.value_proj.weight": (1440, 1440),
                "seq.ska.ska.out_proj.weight": (1440, 1440),
                "seq.ska.ska.beta_proj.weight": (8, 1440),
                "seq.ska.ska.beta_proj.bias": (8,),
                "seq.ska.ska.layerscale_gate": (1440,),
            }
        )
    return sizes


def _name(i, relative):
    family, suffix = relative.split(".", 1)
    return f"{family}_layers.{i}.{suffix}"


def ska_shapes():
    """Trainable flat state, with tied LM head stored only in the embedding."""
    answer = {"embed.weight": (128256, 1440), "norm_f.weight": (1440,)}
    for i in range(43):
        for k, shape in _shapes(i in range(13, 41, 3)).items():
            answer[_name(i, k)] = shape
    return answer


def ska_pack_spec():
    """Stack each tuple along axis 0. Keep embedding and final norm unchanged."""
    spec = {}
    for group, start in (("trunk", 0), ("a", 13), ("b", 14), ("c", 15)):
        indices = range(13) if start == 0 else range(start, 43, 3)
        for k in _shapes(start == 13):
            spec[f"{group}.{k}"] = tuple(_name(i, k) for i in indices)
    return spec


def _fp(a, b):
    # XLA's default TPU dot uses BF16 operands even for f32 array inputs.
    return jnp.matmul(a, b, precision=lax.Precision.HIGHEST)


def _bf(a, b):
    return jnp.matmul(
        a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), preferred_element_type=jnp.float32
    )


def _t(x):
    return x.swapaxes(-1, -2)


def _prefix_factors(g, x):
    # For each row t, whiten by the Gram matrix at entry to this tile.
    # Leading principal submatrices of the dual Cholesky are themselves
    # Cholesky factors for every earlier prefix of the tile.
    l = lax.linalg.cholesky(g)
    eye = jnp.broadcast_to(jnp.eye(x.shape[-1], dtype=x.dtype), g.shape)
    w = lax.linalg.triangular_solve(l, eye, left_side=True, lower=True)
    keys = _fp(x, _t(w))
    dual = lax.linalg.cholesky(_fp(keys, _t(keys)) + jnp.eye(x.shape[-2], dtype=x.dtype))
    z = lax.linalg.triangular_solve(dual, keys, left_side=True, lower=True)
    return w, z


def _apply_inverse(rhs, w, z):
    u = _fp(rhs, _t(w))
    return _fp(u - _fp(jnp.tril(_fp(u, _t(z)), -1), z), w)


def _refined(g, x, rhs, w, z, refine):
    y = _apply_inverse(rhs, w, z)

    def correction(y):
        # At the initial ridge-only boundary the two terms of Woodbury
        # can nearly cancel. Refine from the residual in unwhitened space.
        residual = rhs - _fp(y, g) - _fp(jnp.tril(_fp(y, _t(x)), -1), x)
        return y + _apply_inverse(residual, w, z)

    return lax.cond(refine, correction, lambda y: y, y)


@jax.custom_vjp
def _solve(g, x, rhs, w, z, refine):
    """Row t solves with g + X[:t].T X[:t]. The auxiliaries are shared."""
    return _refined(g, x, rhs, w, z, refine)


def _solve_fwd(g, x, rhs, w, z, refine):
    y = _refined(g, x, rhs, w, z, refine)
    return y, (g, x, y, w, z, refine)


def _solve_bwd(saved, dy):
    # Implicit SPD adjoint. Neither Cholesky is differentiated. Each key
    # contributes to all STRICTLY LATER solves, including via the scan carry.
    g, x, y, w, z, refine = saved
    dr = _refined(g, x, dy, w, z, refine)
    dg = _fp(_t(y), dr)
    dx = -_fp(jnp.triu(_fp(x, _t(y)), 1), dr) - _fp(jnp.triu(_fp(x, _t(dr)), 1), y)
    return -0.5 * (dg + _t(dg)), dx, dr, None, None, None


_solve.defvjp(_solve_fwd, _solve_bwd)


def _tile(a, block):
    # [batch, time, heads, feature] -> [tile, batch, heads, row, feature]
    b, t, h, d = a.shape
    if block < 1 or t == 0 or t % block:
        raise ValueError("sequence length must be a positive multiple of the block size")
    return a.reshape(b, t // block, block, h, d).transpose(1, 0, 3, 2, 4)


def _untile(a):
    n, b, h, s, d = a.shape
    return a.transpose(1, 0, 3, 2, 4).reshape(b, n * s, h, d)


def ska_core(x, q, v, block=128):
    """Exact K=1 exclusive-prefix readout for already weighted [B,T,H,*] inputs.

    Carries only G, lag-one M, C and the last key. The largest score tile
    has block² entries per head, independent of the context length.
    """
    x, q, v = (a.astype(jnp.float32) for a in (x, q, v))
    b, _, h, r = x.shape
    g0 = jnp.broadcast_to(0.0081 * jnp.eye(r, dtype=jnp.float32), (b, h, r, r))
    initial = (
        g0,
        jnp.zeros_like(g0),
        jnp.zeros((b, h, r, v.shape[-1]), jnp.float32),
        jnp.zeros((b, h, 1, r), jnp.float32),
    )

    def step(carry, inputs):
        g, m, c, prev = carry
        k, query, value, first = inputs
        lag = jnp.concatenate((prev, k[..., :-1, :]), axis=-2)
        w, z = lax.stop_gradient(_prefix_factors(g, k))
        u = _solve(g, k, query, w, z, first)
        rhs = _fp(u, _t(m)) + _fp(jnp.tril(_fp(u, _t(lag)), -1), k)
        a = _solve(g, k, rhs, w, z, first)
        y = _fp(a, c) + _fp(jnp.tril(_fp(a, _t(k)), -1), value)
        # Combine three state writes into one contraction.
        writes = _fp(_t(k), jnp.concatenate((k, lag, value), axis=-1))
        dg, dm, dc = jnp.split(writes, (r, 2 * r), axis=-1)
        return (g + dg, m + dm, c + dc, k[..., -1:, :]), y

    xs = (_tile(x, block), _tile(q, block), _tile(v, block), jnp.arange(x.shape[1] // block) == 0)
    return _untile(lax.scan(jax.checkpoint(step, prevent_cse=False), initial, xs)[1])


def mamba2_ssd(x, dt, a, b, c, skip, block=128, *, bf16=True):
    """Chunkwise SSD for shared B,C and per-head A,D. FP32 state and decay."""
    batch, _, heads, width = x.shape
    initial = jnp.zeros((batch, heads, b.shape[-1], width), jnp.float32)
    dot = _bf if bf16 else _fp

    def step(state, inputs):
        xk, delta, bk, ck = inputs
        logp = jnp.cumsum(delta * a[None, :, None, None], axis=-2)
        # Clip before exponentiating the masked upper triangle.
        decay = jnp.tril(jnp.exp(jnp.minimum(logp - _t(logp), 0.0)))
        writes = xk * delta
        # The BC contraction is shared by all heads. Keep it and the
        # state write in high precision to preserve gradients to slow A.
        local = _fp(ck, _t(bk)) * decay
        y = dot(local, writes) + dot(ck, state) * jnp.exp(logp)
        end = logp[..., -1:, :]
        update = _fp(_t(bk), writes * jnp.exp(end - logp))
        return state * jnp.exp(end) + update, y + xk * skip[None, :, None, None]

    xs = tuple(
        _tile(u.astype(jnp.float32), block)
        for u in (x, dt[..., None], b[:, :, None, :], c[:, :, None, :])
    )
    return _untile(lax.scan(jax.checkpoint(step, prevent_cse=False), initial, xs)[1])


def _linear(x, w, dtype):
    # Reproduce low-precision projection outputs with FP32 accumulation.
    return _bf(x, w.T).astype(jnp.bfloat16) if dtype == jnp.bfloat16 else _fp(x, w.T)


def _norm(x, scale):
    x = x.astype(jnp.float32)
    return x * lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-5) * scale


def _conv(x, kernel, bias):
    # Four taps, depthwise, no channelwise convolution lowering required.
    t = x.shape[1]
    width = kernel.shape[-1]
    src = jnp.pad(x.astype(jnp.float32), ((0, 0), (width - 1, 0), (0, 0)))
    return bias + sum(src[:, i : i + t, :] * kernel[:, 0, i] for i in range(width))


def _mamba(x, p, block, dtype):
    heads = p["dt_bias"].shape[0]
    inner = p["norm.weight"].shape[0]
    conv = p["conv1d.bias"].shape[0]
    d = (conv - inner) // 2
    z, raw, dt = jnp.split(_linear(x, p["in_proj.weight"], dtype), (inner, inner + conv), axis=-1)
    activated = jax.nn.silu(_conv(raw, p["conv1d.weight"], p["conv1d.bias"]))
    xbc = activated.astype(dtype)
    u, b, c = jnp.split(xbc, (inner, inner + d), axis=-1)
    out = mamba2_ssd(
        u.reshape(*u.shape[:2], heads, -1),
        jax.nn.softplus(dt.astype(jnp.float32) + p["dt_bias"]),
        -jnp.exp(p["A_log"].astype(jnp.float32)),
        b,
        c,
        p["D"],
        block,
        bf16=dtype == jnp.bfloat16,
    )
    gated = out.reshape(z.shape) * jax.nn.silu(z.astype(jnp.float32))
    return _linear(_norm(gated, p["norm.weight"]), p["out_proj.weight"], dtype)


def _ska(x, p, block, dtype):
    heads = p["beta_proj.bias"].shape[0]
    hr = p["key_proj.weight"].shape[0]
    joint = jnp.concatenate([p[k + "_proj.weight"] for k in ("key", "query", "value", "beta")])
    k, q, v, gates = jnp.split(
        _linear(x, joint, dtype), (hr, 2 * hr, joint.shape[0] - heads), axis=-1
    )

    def head(a):
        return a.astype(jnp.float32).reshape(*a.shape[:2], heads, -1)

    def clip(a):
        a = head(a)
        return a * lax.rsqrt(jnp.maximum(jnp.sum(a * a, axis=-1, keepdims=True) / 32, 1.0))

    beta = jax.nn.sigmoid(gates.astype(jnp.float32) + p["beta_proj.bias"])
    # The historical checkpoint uses symmetric sqrt(beta), gamma=1.05, eta=1.
    s = jnp.sqrt(beta)[..., None]
    y = ska_core(s * clip(k), clip(q), s * head(v), block)
    return _linear(1.05 * y.reshape(v.shape), p["out_proj.weight"], dtype) * p["layerscale_gate"]


def _subtree(flat, prefix):
    return {k[len(prefix) :]: v for k, v in flat.items() if k.startswith(prefix)}


def _layer(h, p, block, reset="none", tail=2048, dtype=jnp.bfloat16):
    def run(name, op, inputs, params):
        if reset in (name, "both"):
            return jnp.concatenate(
                (
                    op(inputs[:, :-tail], params, block, dtype),
                    op(inputs[:, -tail:], params, block, dtype),
                ),
                axis=1,
            )
        return op(inputs, params, block, dtype)

    parallel = "seq.ska.norm.weight" in p
    m = "seq.mamba." if parallel else "seq."
    delta = run("mamba", _mamba, _norm(h, p[m + "norm.weight"]), _subtree(p, m + "mamba."))
    if parallel:
        delta = delta + run(
            "ska", _ska, _norm(h, p["seq.ska.norm.weight"]), _subtree(p, "seq.ska.ska.")
        )
    h = h + delta
    joint = jnp.concatenate((p["mlp.w1.weight"], p["mlp.w2.weight"]))
    a, b = jnp.split(_linear(_norm(h, p["mlp.norm.weight"]), joint, dtype), 2, axis=-1)
    return h + _linear(jax.nn.silu(a) * b, p["mlp.w3.weight"], dtype)


def ska_hidden(
    weights, ids, *, block=128, remat=True, reset="none", tail=2048, dense_dtype=jnp.bfloat16
):
    """Return [B,T,1440] final hidden, keeping the tied projection external.

    In the packed layout trunk.* contains layers 0..12. a.*, b.*, c.* hold
    parallel sites 13,16,...,40 and the first and second plain layers after
    each site respectively. Keep reset, tail, block and remat static for JIT.
    """
    if ids.ndim != 2 or not jnp.issubdtype(ids.dtype, jnp.integer):
        raise ValueError("expected [batch, length] integer token ids")
    if dense_dtype not in (jnp.float32, jnp.bfloat16):
        raise ValueError("expected BF16 or FP32 dense precision")
    if reset not in ("none", "ska", "mamba", "both", "last2"):
        raise ValueError("unknown memory intervention")
    if reset != "none" and (not 0 < tail < ids.shape[1] or tail % block):
        raise ValueError("tail must be a nonempty proper suffix aligned to a block")
    if "trunk.seq.norm.weight" not in weights:
        groups = {
            key: jnp.stack([weights[n] for n in names]) for key, names in ska_pack_spec().items()
        }
    else:
        groups = weights

    def stack(h, layers, mode):
        def step(h, params):
            for p in params:
                h = _layer(h, p, block, mode, tail, dense_dtype)
            return h, None

        op = jax.checkpoint(step, prevent_cse=False) if remat else step
        return lax.scan(op, h, layers)[0]

    h = weights["embed.weight"][ids].astype(jnp.float32)
    h = stack(h, (_subtree(groups, "trunk."),), reset)
    triples = tuple(_subtree(groups, k + ".") for k in ("a", "b", "c"))
    if reset == "last2":
        h = stack(h, jax.tree.map(lambda x: x[:-2], triples), "none")
        h = stack(h, jax.tree.map(lambda x: x[-2:], triples), "ska")
    else:
        h = stack(h, triples, reset)
    return _norm(h, weights["norm_f.weight"])
