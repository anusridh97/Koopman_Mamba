"""Differentiable, blockwise JAX Mamba-3 prefill for the two released 1.5B LMs.

Equations and parameter layouts follow state-spaces/mamba at e9594ce, in
particular modules/mamba3.py, the SISO reference and the TileLang MIMO
*chunk* reference (its partial rotary layout differs from the step test).
Only the single-group, half-rotary, unnormalized-output checkpoints are
supported. The caller owns the shared embedding/output head and loss.

`block` is a matrix tile width. At 128 the QK tile covers 128 SISO tokens
or 32 rank-four MIMO tokens. There is no full-sequence attention matrix.
A layer scan bounds compilation cost; the time scan carries just the FP32
SSM state and integrated phase. Both scans support rematerialization.
"""

import jax
import jax.numpy as jnp


_EMBED = "backbone.embedding.weight"
_FINAL = "backbone.norm_f.weight"
_PREFIX = "backbone.layers."


def _layer_shapes(kind):
    if kind not in ("siso", "mimo"):
        raise ValueError(f"unknown Mamba-3 variant {kind}")
    r = 4 if kind == "mimo" else 1
    # GatedMLP rounds d_intermediate=3824 up to a multiple of 128.
    mlp = 3840 if r == 4 else 4096
    layer = {
        "norm.weight": (2048,),
        "norm2.weight": (2048,),
        "mixer.in_proj.weight": (8192 + 256 * r + 192 + 32, 2048),
        "mixer.out_proj.weight": (2048, 4096),
        "mixer.dt_bias": (64,),
        "mixer.D": (64,),
        "mixer.B_norm.weight": (128,),
        "mixer.C_norm.weight": (128,),
        "mixer.B_bias": (64, r, 128),
        "mixer.C_bias": (64, r, 128),
        "mlp.fc1.weight": (2 * mlp, 2048),
        "mlp.fc2.weight": (2048, mlp),
    }
    if r == 4:
        layer.update({f"mixer.mimo_{s}": (64, r, 64) for s in ("x", "z", "o")})
    return layer


def mamba3_shapes(kind):
    """Original PyTorch parameter shapes, excluding the tied lm_head.weight."""
    shapes = {_EMBED: (128256, 2048), _FINAL: (2048,)}
    shapes.update(
        {f"{_PREFIX}{i}.{k}": shape for k, shape in _layer_shapes(kind).items() for i in range(24)}
    )
    return shapes


def mamba3_pack_spec(kind):
    """Stack each layer parameter once, outside JIT and before training."""
    return {_PREFIX + k: tuple(f"{_PREFIX}{i}.{k}" for i in range(24)) for k in _layer_shapes(kind)}


def _mm(a, b, dtype):
    # Some CPU XLA builds cannot execute batched BF16 -> FP32 dots.
    # Emulate the same rounded inputs and FP32 accumulation in the CPU oracle.
    # TPU keeps native BF16 operands on the matrix units.
    if dtype == jnp.bfloat16 and jax.default_backend() == "cpu":
        return jnp.matmul(
            a.astype(dtype).astype(jnp.float32),
            b.astype(dtype).astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
    precision = jax.lax.Precision.HIGHEST if dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    return jnp.matmul(
        a.astype(dtype), b.astype(dtype), precision=precision, preferred_element_type=jnp.float32
    )


def _rms(x, weight):
    x = x.astype(jnp.float32)
    return (
        x
        * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + 1e-5)
        * weight.astype(jnp.float32)
    )


def _rotary(x, cos, sin, mimo):
    """x is [batch, head, time, rank, state]; phase broadcasts over rank."""
    if mimo:
        # First and third quarters form complex pairs in the TileLang kernel.
        a, b, c, d = jnp.split(x, 4, axis=-1)
        return jnp.concatenate((a * cos - c * sin, b, a * sin + c * cos, d), axis=-1)
    first, passthrough = jnp.split(x, 2, axis=-1)
    a, b = first[..., ::2], first[..., 1::2]
    rotated = jnp.stack((a * cos - b * sin, a * sin + b * cos), axis=-1).reshape(first.shape)
    return jnp.concatenate((rotated, passthrough), axis=-1)


def _tile_scan(fn, init, inputs, remat):
    """Bound saved states in reverse mode for long, full-gradient examples.

    At 64K, rank four and block=128 the ungrouped adjoint would save 2048
    initial states of 2 MiB each per example. With 32 tiles per group the
    reverse sweep needs 64 outer boundaries plus one group's replay. Avoid
    that extra replay at shorter lengths and during forward-only scoring.
    """
    tiles, batch = inputs[0].shape[:2]
    if not remat:
        return jax.lax.scan(fn, init, inputs)
    body = jax.checkpoint(fn, prevent_cse=False)
    group = 32
    if tiles * batch < 1024 or tiles % group:
        return jax.lax.scan(body, init, inputs)

    def replay(carry, group_inputs):
        return jax.lax.scan(body, carry, group_inputs)

    groups = tuple(x.reshape(tiles // group, group, *x.shape[1:]) for x in inputs)
    last, output = jax.lax.scan(jax.checkpoint(replay, prevent_cse=False), init, groups)
    return last, output.reshape(tiles, *output.shape[2:])


def _ssd(w, projected, block, remat, dtype):
    """Collapse trapezoidal writes to one weight per key and a causal diagonal.

    A write at j enters the state with dt[j]*gate[j]. At every later query
    it also contributes dt[j+1]*(1-gate[j+1]) under the same decay. The
    current time's entire rank x rank submatrix uses just the former term.
    The shift happens before chunking so gradients span tile boundaries.
    """
    batch, length, channels = projected.shape
    heads, rank, state = w["mixer.B_bias"].shape
    mimo = rank > 1
    rotate = state // 4
    width = (channels - 2 * rank * state - 3 * heads - rotate) // 2
    if (
        block <= 0
        or block % rank
        or length == 0
        or length % (block // rank)
        or state % 4
        or width <= 0
        or width % heads
    ):
        raise ValueError("invalid Mamba-3 feature dimensions or nonintegral tile count")
    tokens = block // rank
    dim = width // heads
    edges = (width, 2 * width, 2 * width + rank * state, 2 * width + 2 * rank * state)
    z, x, key, query, controls = jnp.split(projected, edges, axis=-1)
    dt_raw, a_raw, gate_raw, theta = jnp.split(
        controls.astype(jnp.float32), (heads, 2 * heads, 3 * heads), axis=-1
    )
    dt = jax.nn.softplus(dt_raw + w["mixer.dt_bias"])
    # Positive, differentiable heavy-tail activation, including at zero.
    a = jnp.where(a_raw >= 0, 1 + a_raw, 1 / (1 - jnp.minimum(a_raw, 0)))
    log_keep = -jnp.maximum(a, 1e-4) * dt
    gate = jax.nn.sigmoid(gate_raw)
    direct = dt * gate
    write = direct + jnp.pad((dt * (1 - gate))[:, 1:], ((0, 0), (0, 1), (0, 0)))
    rate = jnp.tanh(theta) * jnp.pi

    def tiles(t):
        return t.reshape(batch, length // tokens, tokens, *t.shape[2:]).swapaxes(0, 1)

    def token_heads(t):
        return t.reshape(batch, tokens, heads, dim).swapaxes(1, 2)[..., None, :]

    def scan_tile(carry, inputs):
        memory, phase = carry
        k0, q0, v0, z0, interval, log_decay, gamma, weight, omega = inputs
        angle_steps = interval.swapaxes(1, 2)[..., None] * omega[:, None, :, :]
        angles = phase[:, :, None, :] + jnp.cumsum(angle_steps, axis=2)
        # Wrap only between tiles to keep angles well resolved on long streams.
        next_phase = jnp.remainder(angles[:, :, -1, :], 2 * jnp.pi)
        cos = jnp.cos(angles)[..., None, :]
        sin = jnp.sin(angles)[..., None, :]

        def rotate_bc(bc, name):
            bc = _rms(bc.reshape(batch, tokens, rank, state), w[f"mixer.{name}_norm.weight"])
            expanded = bc[:, None] + w[f"mixer.{name}_bias"][None, :, None]
            return _rotary(expanded, cos, sin, mimo).reshape(batch, heads, block, state)

        k = rotate_bc(k0, "B")
        q = rotate_bc(q0, "C")
        v = token_heads(v0).astype(jnp.float32)
        z = token_heads(z0).astype(jnp.float32)
        if mimo:
            v = v * w["mixer.mimo_x"][None, :, None]
            z = z * w["mixer.mimo_z"][None, :, None]
        flat_v = v.reshape(batch, heads, block, dim)

        # Compute the temporal coefficients once per time pair, then broadcast
        # over rank. Never exponentiate an unmasked positive future-time gap.
        prefix = jnp.cumsum(log_decay.swapaxes(1, 2), axis=-1)
        delta = prefix[..., :, None] - prefix[..., None, :]
        decay = jnp.exp(jnp.minimum(delta, 0.0))
        scale = weight.swapaxes(1, 2)
        alpha = jnp.tril(decay * scale[..., None, :], k=-1)
        alpha += jnp.eye(tokens) * gamma.swapaxes(1, 2)[..., None, :]
        scores = _mm(q, k.swapaxes(-2, -1), dtype)
        scores = scores.reshape(batch, heads, tokens, rank, tokens, rank)
        scores = scores * alpha[..., :, None, :, None]
        local = _mm(scores.reshape(batch, heads, block, block), flat_v, dtype)

        def repeat_rank(t):
            return jnp.repeat(t, rank, axis=-1)[..., None]

        history = _mm(q, memory, dtype) * repeat_rank(jnp.exp(prefix))
        y = (local + history).reshape(v.shape)
        y = (y + w["mixer.D"][None, :, None, None, None] * v) * jax.nn.silu(z)
        if mimo:
            y = y * w["mixer.mimo_o"][None, :, None]
        y = y.sum(axis=3).swapaxes(1, 2).reshape(batch, tokens, width)

        # Accumulate the outer products with one matrix multiply per head.
        keep_to_end = jnp.exp(prefix[..., -1:] - prefix)
        k_out = k * repeat_rank(keep_to_end * scale)
        new_memory = memory * jnp.exp(prefix[..., -1:, None])
        new_memory += _mm(k_out.swapaxes(-1, -2), flat_v, dtype)
        return (new_memory, next_phase), y.astype(dtype)

    init = (
        jnp.zeros((batch, heads, state, dim), dtype=jnp.float32),
        jnp.zeros((batch, heads, rotate), dtype=jnp.float32),
    )
    inputs = tuple(map(tiles, (key, query, x, z, dt, log_keep, direct, write, rate)))
    _, out = _tile_scan(scan_tile, init, inputs, remat)
    return out.swapaxes(0, 1).reshape(batch, length, width)


def _layer(w, x, block, remat, dtype):
    # FP32 residual stream throughout. Dense projections use [out, in] weights.
    def project(h, name):
        return _mm(h, w[name + ".weight"].T, dtype).astype(dtype)

    projected = project(_rms(x, w["norm.weight"]), "mixer.in_proj")
    out = _ssd(w, projected, block, remat, dtype)
    x = x + project(out, "mixer.out_proj")
    mlp = project(_rms(x, w["norm2.weight"]), "mlp.fc1")
    values, gates = jnp.split(mlp, 2, axis=-1)
    return x + project(values * jax.nn.silu(gates), "mlp.fc2")


def _layer_scan(step, x, layers, remat):
    if not remat:
        return jax.lax.scan(step, x, layers)[0]
    body = jax.checkpoint(step, prevent_cse=False)
    # One FP32 residual is 512 MiB per example at 64K. Replay layers in
    # groups of four there to keep 6 outer boundaries and one active group.
    if x.shape[0] * x.shape[1] < 32768:
        return jax.lax.scan(body, x, layers)[0]
    grouped = jax.tree.map(lambda v: v.reshape(6, 4, *v.shape[1:]), layers)

    def group(h, g):
        return jax.lax.scan(body, h, g)

    return jax.lax.scan(jax.checkpoint(group, prevent_cse=False), x, grouped)[0]


def mamba3_hidden(weights, ids, *, block=128, remat=True, dense_dtype=jnp.bfloat16):
    """Final normalized hidden states for full-sequence training or scoring.

    Pass flat PyTorch keys or the arrays pre-stacked per mamba3_pack_spec.
    Inputs are token IDs shaped [batch, length]. Require a whole number of
    time tiles. No implicit right-padding or truncation. The optional FP32
    dot mode is intended for diagnostics.
    """
    if ids.ndim != 2 or not jnp.issubdtype(ids.dtype, jnp.integer):
        raise ValueError("expected [batch, length] integer token ids")
    packed = _PREFIX + "norm.weight" in weights
    kind = "mimo" if _PREFIX + ("" if packed else "0.") + "mixer.mimo_x" in weights else "siso"
    spec = mamba3_pack_spec(kind)
    shapes = _layer_shapes(kind)
    layers = {}
    for key, names in spec.items():
        part = key[len(_PREFIX) :]
        arr = weights[key] if packed else jnp.stack([weights[n] for n in names])
        if arr.shape != (24, *shapes[part]):
            raise ValueError(f"wrong shape for {key}: {arr.shape}")
        layers[part] = arr
    if weights[_EMBED].shape != (128256, 2048) or weights[_FINAL].shape != (2048,):
        raise ValueError("unexpected Mamba-3 embedding or output normalization shape")
    x = weights[_EMBED][ids].astype(jnp.float32)

    def body(residual, layer):
        return _layer(layer, residual, block, remat, dense_dtype), None

    x = _layer_scan(body, x, layers, remat)
    return _rms(x, weights[_FINAL])
