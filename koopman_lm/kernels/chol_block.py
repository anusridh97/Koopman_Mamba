"""Compact positive rank-k Cholesky transport for matched SKA training.

See arXiv:2612.00246v1 C.3 and C.7-C.8. For each block we factor only
its exclusive boundary G. For token j, Z holds the j earlier keys in this
block and D their lagged partners, including the cross-block predecessor.
With P=L^-1, U=PZ, V=PD, W=PMP^T and CC^T=I+UU^T, the kernel evaluates

    a = P^T J P q,   b = P^T J (W+UV^T) J P q,   J = C^-T C^-1.

These are G_t^-1 q and G_t^-1 M_t G_t^-1 q. The adjoint swaps M_t
and M_t^T. Only the warm prefix and flagged queries need dense factors.
"""
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from .chol_stats import record_fallback
from .inverse_cholesky import _stage_flags
from .lin_alg import exclusive_cumsum


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load
    return load(name="ska_chol_block_r32_v2",
                sources=[str(Path(__file__).with_name("csrc") / "chol_block.cu")],
                extra_cuda_cflags=["-O3", "-std=c++17", "-lineinfo"],
                extra_cflags=["-O3", "-std=c++17"], with_cuda=True)


def _tiles(x, size):
    batch, length, heads, rank = x.shape
    if length % size:
        x = F.pad(x, (0, 0, 0, 0, 0, (-length) % size))
    return x.reshape(batch, -1, size, heads, rank).transpose(2, 3).contiguous()


def _tokens(tiles, length):
    return tiles.transpose(2, 3).flatten(1, 2)[:, :length]


def _previous(x):
    return F.pad(x[:, :-1], (0, 0, 0, 0, 1, 0))


# A rank-32 prefix starts nearly singular in many directions. Keep the
# original per-token factorization through two ranks of observations.
_WARM = 64


@torch.no_grad()
def _boundary(keys, prev, ridge, *, stage_mask=False):
    start = _WARM // keys.shape[-2]

    rank = keys.shape[-1]
    eye = torch.eye(rank, dtype=keys.dtype, device=keys.device)
    g = exclusive_cumsum(keys.mT @ keys, 1) + ridge * eye
    g = g[:, start:].reshape(-1, rank, rank)
    g = (g + g.mT) * 0.5 + 1e-4 * eye
    lower, info = torch.linalg.cholesky_ex(g)
    # Never send an invalid factor to the triangular solve.
    lower = torch.where((info != 0)[:, None, None], eye, lower)
    p = torch.linalg.solve_triangular(lower, eye.expand_as(lower), upper=False)
    # tr(G^-1) detects unobserved directions, even for a long zero prefix.
    # The dimensionless trace product catches anisotropic, high-energy keys.
    # Both guards use only writes preceding this tile, never future keys.
    energy = p.square().sum((-1, -2))
    cond = energy * g.diagonal(dim1=-2, dim2=-1).sum(-1)
    unsafe = (info != 0) | ~(energy <= rank) | ~(cond <= rank**3)
    # Queue the mask before all independent lag, whitening and kernel work.
    mask = _stage_flags(unsafe) if stage_mask else unsafe
    p = p.masked_fill(unsafe[:, None, None], 0.)
    m = exclusive_cumsum(keys.mT @ prev, 1)[:, start:].reshape(-1, rank, rank)
    w = p @ m @ p.mT
    # Row 0 is the key just before this block. The last current key is
    # needed only by the next block, never by a query in this block.
    u = prev[:, start:].flatten(0, 2) @ p.mT
    return p.contiguous(), w.contiguous(), u.contiguous(), mask


def _suffix(x):
    return exclusive_cumsum(x.flip(1), 1).flip(1)


def _key_gradient(x, prev, a, b, c, d, length):
    """Apply the reverse exclusive prefixes to both occurrences of a key.

    dG_t = -sym(c b^T + d a^T), dM_t = c a^T. Each write is xx^T
    and x prev^T. Contract later blocks first, then later tokens in the
    same block. Shift the lagged gradient only after removing padding.
    """
    f = _suffix(c.mT @ b + d.mT @ a)
    e = _suffix(c.mT @ a)
    dx = prev @ e.mT - x @ (f + f.mT)
    dp = x @ e

    def upper(left, right):
        return torch.triu(left @ right.mT, diagonal=1)

    xc = upper(x, c)
    dx = dx + (upper(prev, a) - upper(x, b)) @ c - xc @ b
    dx = dx - upper(x, a) @ d - upper(x, d) @ a
    dp = _tokens(dp + xc @ a, length)
    return _tokens(dx, length) + F.pad(dp[:, 1:], (0, 0, 0, 0, 0, 1))


class _BlockCore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, q, p, w, u, kernel, cache_coefficients):
        n, size, rank = u.shape
        rhs = _tiles(q[:, _WARM:], size)
        # One FP32 row per active q column plus one inv_d for k=1..S-1.
        cache = ()
        if cache_coefficients:
            cache = (u.new_empty(n, (size - 1) * (size + 2) // 2, rank),)
        a, b = kernel(p, w, u, rhs.flatten(0, 2), False, *cache)
        ctx.save_for_backward(x, p, w, u, a, b, *cache)
        ctx.kernel = kernel
        return _tokens(b.reshape_as(rhs), x.shape[1] - _WARM)

    @staticmethod
    def backward(ctx, grad):
        x, p, w, u, a, b, *cache = ctx.saved_tensors
        size = u.shape[1]
        with torch.autocast(x.device.type, enabled=False):
            # c = G_t^-1 grad, d = G_t^-1 M_t^T c.
            c, d = ctx.kernel(p, w, u, _tiles(grad, size).flatten(0, 2), True, *cache)
            keys = _tiles(x, size)
            # Early keys still receive gradients from all later queries.
            # Pad only the adjoint contributions of the dense query prefix.
            def extend(t):
                tail = t.reshape_as(keys[:, _WARM // size:])
                return F.pad(tail, (0, 0, 0, 0, 0, 0, _WARM // size, 0))

            a, b, c, d = (extend(t) for t in (a, b, c, d))
            dx = _key_gradient(keys, _tiles(_previous(x), size), a, b, c, d, x.shape[1])
            return dx, _tokens(d, x.shape[1]), None, None, None, None, None


def _reference(x, q, ridge):
    from .inverse_cholesky import exact_stats, prefix_inverse_factors, ska_core_inv_chol

    g, m, _, query, _ = exact_stats(x, x, q, x, ridge, materialize_cv=False)
    p = prefix_inverse_factors(g, overlap=g.is_cuda)
    return ska_core_inv_chol(g, m, None, query, p, 1).reshape_as(q)


def _repair(x, q, tail, ridge, size, flagged):
    """Replay writes once per affected (sample, head), solve only selected queries.

    Reusing the boundary's rounded tile sums here is unsafe for nearly
    singular Grams. Match exact_stats' time-ordered cumsum, including the
    cross-tile lag. Earlier keys must receive gradients even in clean tiles.
    """
    from .inverse_cholesky import prefix_inverse_factors, ska_core_inv_chol

    batch, length, heads, rank = x.shape
    # Build the small ragged index plan on hits only. The boundary order
    # is (sample, block, head). Padding never gets a query or a solve.
    flagged = flagged.view(batch, -1, heads).transpose(1, 2)
    selected = flagged.repeat_interleave(size, dim=-1)[..., :length - _WARM]
    selected = F.pad(selected, (_WARM, 0), value=True)

    # Group the warm queries with each head's selected queries. This keeps
    # one reverse cumsum for their overlapping histories in backward, and
    # one batched factorization (including the usual jitter check). Stop
    # each history at its last requested query. Clean heads stop at 64.
    grams, lags, rows = [], [], []
    ends = (selected * torch.arange(1, length + 1, device="cpu")).amax(dim=-1)
    for end in ends.unique().tolist():
        b, h = (ends == end).nonzero(as_tuple=True)
        pair, time = selected[b, h].nonzero(as_tuple=True)
        rows.append((b[pair] * length + time) * heads + h[pair])
        slots = (pair * end + time).to(x.device, non_blocking=True)
        b, h = torch.stack((b, h)).to(x.device, non_blocking=True).unbind()
        keys = x[b, :end, h]

        def gather_prefix(right):
            writes = keys.unsqueeze(-1) * right.unsqueeze(-2)
            return exclusive_cumsum(writes, 1).flatten(0, 1).index_select(0, slots)

        grams.append(gather_prefix(keys))
        lags.append(gather_prefix(F.pad(keys[:, :-1], (0, 0, 1, 0))))

    idx = torch.cat(rows).to(x.device, non_blocking=True)
    eye = torch.eye(rank, device=x.device, dtype=x.dtype)
    g = torch.cat(grams) + ridge * eye
    g = (g + g.mT) * 0.5 + 1e-4 * eye
    query = q.reshape(-1, rank).index_select(0, idx).unsqueeze(-1)
    p = prefix_inverse_factors(g, overlap=g.is_cuda)
    y = ska_core_inv_chol(g, torch.cat(lags), None, query, p, 1)
    # Every warm row is overwritten. index_copy also suppresses gradients
    # through the replaced compact reads, never through their earlier keys.
    out = F.pad(tail, (0, 0, 0, 0, _WARM, 0))
    return out.reshape(-1, rank).index_copy(0, idx, y.squeeze(-1)).reshape_as(q)


def _hybrid(x, q, ridge, size, kernel, *, cache_coefficients=False):
    """Inject the kernel for CPU equation tests without a production CPU fallback."""
    if x.shape[1] <= _WARM:
        return _reference(x, q, ridge)
    p, w, u, read_mask = _boundary(
        _tiles(x, size), _tiles(_previous(x), size), ridge, stage_mask=True)
    save = cache_coefficients and torch.is_grad_enabled() and (x.requires_grad or q.requires_grad)
    tail = _BlockCore.apply(x, q, p, w, u, kernel, save)
    flagged = read_mask()
    count = int(flagged.count_nonzero())
    record_fallback(count, flagged.numel())
    if count:
        return _repair(x, q, tail, ridge, size, flagged)
    head = _reference(x[:, :_WARM], q[:, :_WARM], ridge)
    return torch.cat((head, tail), dim=1)


def cuda_chol_core(x, q, ridge, size):
    if x.ndim != 4 or x.shape != q.shape or x.shape[-1] != 32 or x.numel() == 0:
        raise ValueError("blocked Cholesky needs nonempty matching [B,T,H,32] keys and queries")
    if x.dtype != torch.float32 or q.dtype != x.dtype or x.device != q.device:
        raise ValueError("blocked Cholesky requires FP32 keys and queries on one device")
    if not x.is_cuda:
        raise RuntimeError("ska_chol_block_size requires CUDA. Use 0 for the reference path.")
    with torch.autocast("cuda", enabled=False):
        return _hybrid(x, q, ridge, size, _extension().apply_block, cache_coefficients=True)
