"""Scoped probes for an offline copy of the matched parallel SKA model."""
from contextlib import ExitStack, contextmanager

import torch


_TARGETS = ((37,), (40,), (37, 40))
_VARIANTS = {"baseline": ("baseline", ())}
_VARIANTS.update({
    f"{kind}_" + "_".join(map(str, targets)): (kind, targets)
    for kind in ("gamma1", "off") for targets in _TARGETS
})
CASES = tuple(_VARIANTS)


def ska_blocks(model):
    """Map training's zero-based sequence indices to the inner SKABlocks."""
    if model.training:
        raise ValueError("SKA diagnostics require a separate model in eval mode")
    if model.cfg.ska_mode != "parallel":
        raise ValueError("expected the matched parallel SKA model")
    blocks = {}
    for i in model.cfg.ska_layer_indices:
        pair = model.seq_layers[i]
        block = pair.ska
        if pair.mamba._ablate or block._ablate or block.short_conv is not None:
            raise ValueError(f"L{i}: expected both branches active and no short conv")
        if block.ska.layerscale_gate is None:
            raise ValueError(f"L{i}: missing LayerScale")
        blocks[i] = block
    return blocks


@contextmanager
def ablation(model, name):
    """Temporarily change only the requested SKA branches, never their Mamba peers."""
    kind, targets = _VARIANTS[name]
    blocks = ska_blocks(model)
    with ExitStack() as stack:
        for i in targets:
            block = blocks[i]
            if kind == "off":
                # SKABlock.forward returns x; the parallel mixer still runs Mamba.
                stack.callback(setattr, block, "_ablate", block._ablate)
                block._ablate = True
            else:
                # The fixed-gamma forward reads this Python scalar, not ssn_gamma.
                # Do not mutate parameters or buffers in the loaded state_dict.
                ska = block.ska
                old = ska._gamma_const
                if old is None or old == 1.0 or ska._resolve_gamma() != old:
                    raise ValueError(f"L{i}: expected fixed non-unit gamma")
                stack.callback(setattr, ska, "_gamma_const", old)
                ska._gamma_const = 1.0
                if ska._resolve_gamma() != 1.0:
                    raise RuntimeError(f"L{i}: gamma override did not take effect")
        yield


def _mean_norm(x):
    return x.float().norm(dim=-1).mean()


def _ratio(a, b):
    return a / b.clamp_min(1e-30)


def _channel_shares(x):
    energy = x.float().square().sum(dim=(0, 1))
    return _ratio(energy, energy.sum())


def _attach(stack, layer, block, rows, on_input):
    """Reduce actual activations in place in the forward sequence, saving only scalars."""
    ska = block.ska
    metrics = {}

    @torch.no_grad()
    def before_ska(module, args):
        # Ignore the callback return: a pre-hook returning a tensor rewrites the input.
        on_input(layer, module, args[0])

    @torch.no_grad()
    def projection(module, args, out):
        metrics["outproj_norm"] = module.weight.float().norm()
        metrics["pre_proj_norm"] = _mean_norm(args[0])
        metrics["pre_scale_norm"] = _mean_norm(out)
        metrics["projection_gain"] = _ratio(metrics["pre_scale_norm"], metrics["pre_proj_norm"])
        metrics["pre_top1_share"] = _channel_shares(out).max()

    @torch.no_grad()
    def branch(module, args, out):
        gate = module.layerscale_gate.float().abs()
        metrics["gate_mag"] = gate.mean()
        metrics["gate_abs_max"] = gate.max()
        metrics["post_scale_norm"] = _mean_norm(out)
        metrics["layerscale_gain"] = _ratio(metrics["post_scale_norm"], metrics["pre_scale_norm"])
        # Distinguish channels with the largest updates from those with largest |gate|.
        frac = _channel_shares(out)
        top = frac.topk(min(10, frac.numel())).values
        metrics["post_top1_share"] = top[0]
        metrics["post_top10_share"] = top.sum()
        largest = gate.argsort(descending=True, stable=True)[:10]
        metrics["largest_gates_top10_share"] = frac[largest].sum()

    @torch.no_grad()
    def residual(module, args, out):
        x = args[0]
        # Match SKAHealthMonitor: subtract in the forward dtype, then cast.
        # This can differ from the isolated post-LayerScale branch above.
        delta = (out - x).float().norm(dim=-1)
        metrics["stream_norm"] = _mean_norm(x)
        metrics["residual_delta"] = delta.mean()
        metrics["residual_over_stream"] = _ratio(delta.mean(), metrics["stream_norm"])
        metrics["residual_p99"] = delta.quantile(0.99)
        metrics["residual_max"] = delta.max()
        if "post_scale_norm" not in metrics:
            raise RuntimeError(f"L{layer}: missing active SKA output in baseline")
        values = torch.stack(list(metrics.values())).tolist()
        rows.append(dict(layer=layer, tokens=delta.numel(), gamma=float(ska._resolve_gamma()),
                         **dict(zip(metrics, values))))
        metrics.clear()

    if on_input is not None:
        stack.callback(ska.register_forward_pre_hook(before_ska).remove)
    stack.callback(ska.out_proj.register_forward_hook(projection).remove)
    stack.callback(ska.register_forward_hook(branch).remove)
    stack.callback(block.register_forward_hook(residual).remove)


@contextmanager
def capture(model, on_input=None):
    """One row per active SKA layer and forward; gains are ratios of mean token norms.

    Shares are fractions of total squared activation across tokens and channels.
    on_input(layer, ska, normalized_input) optionally samples the baseline operators.
    """
    rows = []
    with ExitStack() as stack:
        for i, block in ska_blocks(model).items():
            _attach(stack, i, block, rows, on_input)
        yield rows
