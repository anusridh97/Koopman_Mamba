"""Offline SKA diagnostics. This module never changes the model or repair policy.

Chunk metrics replay the health proxy on sampled chunk starts. Token metrics rebuild
exclusive prefixes at those starts and inside each chunk in FP64, starting from
forward-precision gated keys/values. They describe the mathematical operator, not
the rounding error of the compact CUDA kernel. All gains are means of per-query
output/input L2 norm ratios. The gamma factor is assigned to the operator stage.
"""
import torch
import torch.nn.functional as F

from koopman_lm.diagnostics.ska import spectral_radius
from koopman_lm.kernels import chol_block
from koopman_lm.kernels.chunk_stats import causal_normalize, chunk_stats
from koopman_lm.kernels.lin_alg import exclusive_cumsum, spec_w, whiten_M


def _guard_codes(x, ridge, size):
    """Replay all active guard checks, partitioning overlaps and prioritizing info."""
    b, t, h, r = x.shape
    if not size or t <= chol_block._WARM:
        return torch.empty((b, 0, h), dtype=torch.int64)
    keys = chol_block._tiles(x, size)
    start = chol_block._WARM // size
    eye = torch.eye(r, dtype=x.dtype, device=x.device)
    g = exclusive_cumsum(keys.mT @ keys, 1) + ridge * eye
    g = g[:, start:].reshape(-1, r, r)
    g = (g + g.mT) * 0.5 + 1e-4 * eye
    lower, info = torch.linalg.cholesky_ex(g)
    lower = torch.where((info != 0)[:, None, None], eye, lower)
    p = torch.linalg.solve_triangular(lower, eye.expand_as(lower), upper=False)
    energy = p.square().sum((-1, -2))
    cond = energy * g.diagonal(dim1=-2, dim2=-1).sum(-1)
    code = (~(energy <= r)).long() + 2 * (~(cond <= r**3)).long()
    code = torch.where(info != 0, 4, code)
    # Fail closed if these diagnostic equations drift from the production code.
    prev = chol_block._tiles(chol_block._previous(x), size)
    actual = chol_block._boundary(keys, prev, ridge)[-1]
    if not torch.equal(code.ne(0), actual):
        raise RuntimeError("Cholesky guard replay disagrees with the production mask")
    return code.reshape(b, -1, h).cpu()


def _counts(codes):
    clean, energy, condition, both, failure = torch.bincount(
        codes.flatten(), minlength=5).tolist()
    return dict(blocks=codes.numel(), fallback_blocks=codes.numel() - clean,
                chol_fail=failure, energy_only=energy, condition_only=condition,
                both_guards=both)


def _beta_stats(beta):
    lo, mid, hi = beta.flatten().quantile(torch.tensor([.05, .5, .95])).tolist()
    return dict(beta_mean=beta.mean().item(), beta_p05=lo, beta_p50=mid, beta_p95=hi,
                beta_lt_001=(beta < .01).float().mean().item(),
                beta_gt_099=(beta > .99).float().mean().item(),
                beta_sd_token=beta.std(1, unbiased=False).mean().item(),
                beta_sd_head=beta.mean((0, 1)).std(unbiased=False).item())


def _chunk_operators(x, q, v, ridge, cs, starts, gamma, seed):
    """Full eigenspectrum versus the monitor's 12 iterations on identical matrices."""
    b, _, h, r = x.shape
    g, m, *_ = chunk_stats(x, x, q, v, ridge, cs)
    ids = [t // cs for t in starts]
    g, m = (a.reshape(b, -1, h, r, r)[:, ids].reshape(-1, r, r) for a in (g, m))
    lower, info = torch.linalg.cholesky_ex(g)
    if (info > 0).any():
        bad = info > 0
        lower[bad] = torch.linalg.cholesky(
            g[bad] + 1e-4 * torch.eye(r, device=x.device, dtype=x.dtype))
    w = whiten_M(lower, m)
    a = spec_w(w).unsqueeze(-1) * w * gamma
    # Use the existing estimator without consuming any of the caller's random stream.
    with torch.random.fork_rng(devices=[x.device.index] if x.is_cuda else []):
        if x.is_cuda:
            torch.cuda.default_generators[x.device.index].manual_seed(seed)
        else:
            torch.random.default_generator.manual_seed(seed)
        power = spectral_radius(a).reshape(b, -1, h).cpu().double()
    exact = torch.linalg.eigvals(a.cpu().double()).abs().amax(-1).reshape_as(power)
    return power, exact


def _token_metrics(x, q, v, ridge, positions, gamma):
    """Use O(B*H*(T*(P+r) + n_samples*(P+r)*r)) space, never a T-by-T attention map."""
    r = x.shape[-1]
    x, v = x.transpose(1, 2).double(), v.transpose(1, 2).double()
    grams, lags, values = [], [], []
    for t in positions:
        prefix = x[:, :, :t]
        grams.append(prefix.mT @ prefix)
        lags.append(prefix[:, :, 1:].mT @ prefix[:, :, :-1])
        values.append(v[:, :, :t].mT @ prefix)
    g, m, c = (torch.stack(a, dim=1) for a in (grams, lags, values))
    eye = torch.eye(r, device=x.device, dtype=x.dtype)
    g = (g + g.mT) * .5 + (ridge + 1e-4) * eye
    p = torch.linalg.solve_triangular(torch.linalg.cholesky(g), eye.expand_as(g), upper=False)
    w = p @ m @ p.mT
    query = q[:, positions].double().unsqueeze(-1)
    u = p @ query
    filtered = gamma * (w @ u)
    unwhite = p.mT @ filtered
    readout = c @ unwhite

    def gain(after, before):
        norm = torch.linalg.vector_norm
        return (norm(after, dim=(-2, -1)) / norm(before, dim=(-2, -1)).clamp_min(1e-30)).cpu()

    # LAPACK on the few sampled 32x32 matrices avoids many small GPU eigensolves.
    w = w.cpu()
    rho = torch.linalg.eigvals(w).abs().amax(-1)
    sigma = torch.linalg.svdvals(w)[..., 0]
    lam = torch.linalg.eigvalsh(g.cpu())[..., 0]
    return dict(token_rho_unscaled=rho, token_rho_exact=abs(gamma) * rho,
                token_rho_gt1=(abs(gamma) * rho > 1).double(),
                sigma_max=abs(gamma) * sigma, sigma_max_unscaled=sigma,
                lambda_min_over_ridge=lam / ridge,
                query_norm=query.norm(dim=(-2, -1)).cpu(),
                readout_norm=readout.norm(dim=(-2, -1)).cpu(),
                whiten_gain=gain(u, query), operator_gain=gain(filtered, u),
                unwhiten_gain=gain(unwhite, filtered), value_gain=gain(readout, unwhite),
                query_to_value_gain=gain(readout, query))


def _sample_rows(metrics, positions, codes, size, beta, power, exact):
    """Retain paired observations. Beta is the current write, outside the read prefix."""
    reasons = ("clean", "energy_only", "condition_only", "both_guards", "chol_fail")
    rows = []
    for batch in range(beta.shape[0]):
        for j, t in enumerate(positions):
            for head in range(beta.shape[-1]):
                guard = "inactive"
                if size and t >= chol_block._WARM:
                    guard = reasons[codes[batch, (t - chol_block._WARM) // size, head]]
                row = dict(batch=batch, head=head, t=t, guard=guard,
                           beta=beta[batch, t, head].item(),
                           chunk_rho_power=power[batch, j // 2, head].item(),
                           chunk_rho_exact=exact[batch, j // 2, head].item())
                row.update({k: a[batch, j, head].item() for k, a in metrics.items()})
                rows.append(row)
    return rows


@torch.no_grad()
def probe_operators(ska, hidden_states, *, max_batch=1, sample_chunks=4, seed=42):
    """Take the normalized SKAModule input under the forward's autocast context.

    Exclude chunk 0 (empty history). Sample evenly spaced chunks, each at its
    boundary and last real token. All beta and guard statistics cover the whole
    selected batch, independent of eigensampling. Returns JSON-compatible scalars.
    """
    if not ska.inverse_cholesky or ska.prefix_scan or ska.power_K != 1:
        raise ValueError("probe requires the matched K=1 inverse-Cholesky model")
    cs, h, r = ska.chunk_size, ska.H, ska.rank
    ridge, gamma = float(ska.ridge_eps), float(ska._resolve_gamma())
    x = hidden_states[:max_batch]
    b, t, _ = x.shape
    if b < 1 or max_batch < 1 or sample_chunks < 1 or cs < 2 or t < cs + 2 or ridge <= 0:
        raise ValueError("need a positive batch, sample count, ridge and a nonempty second chunk")
    n = (t - 2) // cs
    starts = (torch.linspace(1, n, min(n, sample_chunks)).round().long() * cs).tolist()
    positions = [i for s in starts for i in (s, min(s + cs - 1, t - 1))]
    # Preserve projection fusion and beta precision, then switch to the SKA core dtype.
    weight = torch.cat([m.weight for m in (ska.key_proj, ska.query_proj, ska.value_proj)])
    projections = F.linear(x, weight).split((h * r, h * r, h * ska.P), dim=-1)
    beta = ska._resolve_beta(x).to(ska._core_dtype)
    with torch.amp.autocast(x.device.type, enabled=False):
        key, q, v = (z.reshape(b, t, h, -1).to(ska._core_dtype) for z in projections)
        key = causal_normalize(key, ska.norm_clip_c)
        q = causal_normalize(q, ska.norm_clip_c)
        key, v = ska._weight_key_value(key, beta, v)
        codes = _guard_codes(key, ridge, ska.chol_block_size)
        power, exact = _chunk_operators(key, q, v, ridge, cs, starts, gamma, seed)
        metrics = _token_metrics(key, q, v, ridge, positions, gamma)
    beta = beta.float().cpu()
    if not all(torch.isfinite(a).all() for a in (beta, power, exact, *metrics.values())):
        raise FloatingPointError("nonfinite SKA diagnostics")
    samples = _sample_rows(metrics, positions, codes, ska.chol_block_size, beta, power, exact)
    token = metrics["token_rho_exact"]
    metrics.update(chunk_rho_power=power, chunk_rho_exact=exact,
                   power_abs_error=(power - exact).abs(),
                   boundary_rho_exact=token[:, ::2], interior_rho_exact=token[:, 1::2],
                   boundary_abs_error=(exact - token[:, ::2]).abs(),
                   interior_abs_error=(exact - token[:, 1::2]).abs())

    def summary(heads):
        out = {name: a[..., heads].mean().item() for name, a in metrics.items()}
        out.update(_counts(codes[..., heads]))
        out.update(_beta_stats(beta[..., heads]))
        out.update(sample_count=token[..., heads].numel(),
                   token_rho_max=token[..., heads].max().item())
        return out

    result = summary(slice(None))
    result.update(gamma=gamma, chol_block_size=ska.chol_block_size,
                  sample_positions=positions, samples=samples,
                  per_head=[dict(head=i, **summary(slice(i, i + 1))) for i in range(h)])
    result["guard_windows"] = [
        dict(first_token=chol_block._WARM + j * ska.chol_block_size,
             **_counts(codes[:, j:j + 16])) for j in range(0, codes.shape[1], 16)]
    return result
