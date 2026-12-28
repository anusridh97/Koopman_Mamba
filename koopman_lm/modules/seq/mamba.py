import torch.nn as nn
from koopman_lm.config import KoopmanLMConfig
from koopman_lm.modules.norm import make_norm


class Mamba2Block(nn.Module):
    """Pre-norm Mamba-2 sequence layer. Requires mamba_ssm."""
    def __init__(self, cfg: KoopmanLMConfig):
        super().__init__()
        from mamba_ssm import Mamba2
        self.norm = make_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps)
        # headdim is passed only when the config pins it, so existing configs
        # keep mamba_ssm's own default (64) and their parameter counts.
        extra = {}
        if getattr(cfg, "mamba_headdim", None) is not None:
            extra["headdim"] = cfg.mamba_headdim
        self.mamba = Mamba2(
            d_model=cfg.d_model,
            d_state=cfg.d_state,
            d_conv=cfg.d_conv,
            expand=cfg.mamba_expand,
            **extra,
        )
        proj = self.mamba.in_proj
        if (isinstance(proj, nn.Linear) and proj.bias is None
                and proj.weight.shape == (6061, 1440)):
            from .aligned import AlignedLinear
            aligned = AlignedLinear(1440, 6061, bias=False, device="meta")
            aligned.weight = proj.weight
            self.mamba.in_proj = aligned
        self._ablate = False

    def forward(self, x):
        if self._ablate:
            return x
        return x + self.mamba(self.norm(x))


__all__ = ["Mamba2Block"]
