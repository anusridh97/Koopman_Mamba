"""Strict frozen-source loaders and differentiable prefill for the 1.5B study.

Callers own train/eval mode, BF16 autocast, the output projection and the loss.
No code here changes the checkpoint, approximates a prefix, or calls decode.
"""

import hashlib
import json
from pathlib import Path
import subprocess

import torch
from torch.utils.checkpoint import checkpoint


from identities import PARAMS, UPSTREAM, WEIGHTS


def _ska_config(path):
    from koopman_lm.config import KoopmanLMConfig, config_hash
    from torch.torch_version import TorchVersion

    with torch.serialization.safe_globals([KoopmanLMConfig, TorchVersion]):
        meta = torch.load(path, map_location="cpu", weights_only=True)
    if meta["model_type"] != "koopman" or meta["step"] != 190_734:
        raise ValueError("Expected the matched 100B Koopman final at step 190734")
    stored = meta["cfg"]
    if not isinstance(stored, KoopmanLMConfig):
        raise ValueError("Expected the checkpoint-local KoopmanLMConfig")
    # Revalidate and fill the identity-transparent defaults added after training.
    cfg = KoopmanLMConfig(**vars(stored))
    if config_hash(cfg) != meta["cfg_hash"]:
        raise ValueError("SKA checkpoint configuration hash mismatch")
    required = dict(
        d_model=1440,
        n_layers=43,
        max_seq_len=2048,
        vocab_size=128256,
        ska_n_heads=8,
        ska_rank=32,
        ska_power_K=1,
        ska_mode="parallel",
        ska_layer_indices=tuple(range(13, 41, 3)),
        ska_ridge=0.008,
        ska_eta_value=1.0,
        ska_eta_learnable=False,
        ska_norm_clip=True,
        ska_gamma_value=1.05,
        ska_gamma_learnable=False,
        ska_inverse_cholesky=True,
        ska_prefix_scan=False,
        ska_chol_block_size=0,
        ska_readout_block_size=0,
        ska_beta_policy="learned",
        ska_layerscale=True,
        ska_short_conv=False,
        compute_precision="bf16",
        ska_precision="fp32",
        tie_embeddings=True,
    )
    bad = [key for key, expected in required.items() if getattr(cfg, key) != expected]
    if bad:
        raise ValueError(f"Wrong archived SKA configuration: {bad}")
    return cfg


def _mamba_config(kind, path):
    config = json.loads(path.read_text())
    mimo = kind == "mimo"
    dims = dict(
        d_model=2048,
        d_intermediate=3824 if mimo else 4096,
        n_layer=24,
        vocab_size=128256,
        attn_layer_idx=[],
        rms_norm=True,
        fused_add_norm=not mimo,
        residual_in_fp32=True,
        tie_embeddings=True,
    )
    ssm = dict(
        layer="Mamba3",
        is_mimo=mimo,
        chunk_size=16 if mimo else 64,
        d_state=128,
        expand=2,
        headdim=64,
        ngroups=1,
        rope_fraction=0.5,
        A_floor=1e-4,
        is_outproj_norm=False,
    )
    if mimo:
        ssm["mimo_rank"] = 4
    for section, required in ((config, dims), (config["ssm_cfg"], ssm)):
        bad = [k for k, v in required.items() if section.get(k) != v]
        if bad:
            raise ValueError(f"Wrong Mamba-3 {kind} configuration: {bad}")
    return config


def _check_upstream(module_path):
    """The older dispatch can load weights and still give invalid predictions."""
    root = Path(module_path).resolve().parents[2]
    try:

        def git(*args):
            cmd = ["git", "--no-optional-locks", "-C", str(root), *args]
            return subprocess.check_output(cmd, text=True).strip()

        if git("rev-parse", "HEAD") == UPSTREAM and not git(
            "status", "--porcelain", "--untracked-files=no", "--", "mamba_ssm"
        ):
            return
    except (OSError, subprocess.CalledProcessError):
        pass
    raise RuntimeError(
        f"Prepend a clean state-spaces/mamba checkout at {UPSTREAM} "
        f"to PYTHONPATH, imported {module_path}"
    )


def _build_mamba(kind, config, device):
    import mamba_ssm.models.mixer_seq_simple as mss
    from mamba_ssm.models.config_mamba import MambaConfig
    from mamba_ssm.modules.mamba3 import Mamba3

    _check_upstream(mss.__file__)
    model = mss.MambaLMHeadModel(MambaConfig(**config), device=device, dtype=torch.float32)
    if any(
        not isinstance(layer.mixer, Mamba3) or layer.mixer.is_mimo != (kind == "mimo")
        for layer in model.backbone.layers
    ):
        raise RuntimeError("Mamba-3 native dispatch mismatch")
    return model


def load(kind, path, device="cuda"):
    """Load an original matched final directory. Apply continuation weights afterwards."""
    if kind not in WEIGHTS:
        raise ValueError(f"Unknown model {kind}")
    root = Path(path)
    if kind == "ska":
        cfg = _ska_config(root / "meta.pt")
        file = root / "model.pt"
    else:
        cfg = _mamba_config(kind, root / "config.json")
        file = root / "pytorch_model.bin"
    with file.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != WEIGHTS[kind]:
        raise ValueError(f"Wrong {kind} base weights at {file}, SHA256 {digest}")

    if kind == "ska":
        from koopman_lm.models.koopman_lm import KoopmanLM

        model = KoopmanLM(cfg).to(device=device, dtype=torch.float32)
    else:
        model = _build_mamba(kind, cfg, device)
    n = sum(p.numel() for p in model.parameters())
    if n != PARAMS[kind] or any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError(f"Expected {PARAMS[kind]} FP32 parameters, got {n} for {kind}")
    state = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
    state = state.get("state_dict", state)
    if kind == "ska":
        plain = {k.replace("._orig_mod.", "."): v for k, v in state.items()}
        if len(plain) != len(state):
            raise ValueError("Compiled checkpoint keys collide")
        state = plain
    model.load_state_dict(state, strict=True)
    return model


def _mamba_remat(backbone, ids):
    # Mirror e9594ce MixerModel.forward, retaining both state and residual.
    h, residual = backbone.embedding(ids), None
    for layer in backbone.layers:
        h, residual = checkpoint(layer, h, residual, inference_params=None, use_reentrant=False)
    norm = backbone.norm_f
    if backbone.fused_add_norm:
        from mamba_ssm.models.mixer_seq_simple import RMSNorm, layer_norm_fn

        return layer_norm_fn(
            h,
            norm.weight,
            norm.bias,
            eps=norm.eps,
            residual=residual,
            prenorm=False,
            residual_in_fp32=backbone.residual_in_fp32,
            is_rms_norm=isinstance(norm, RMSNorm),
        )
    return norm((h + residual).to(norm.weight.dtype))


def _pair(h, seq, mlp):
    return mlp(seq(h))


def _reset_layer(seq, h, index, reset, tail):
    def split(branch):
        return torch.cat(
            (branch(h[:, :-tail].contiguous()), branch(h[:, -tail:].contiguous())), dim=1
        )

    if reset == "both":
        return split(seq)
    if not hasattr(seq, "ska"):
        return split(seq) if reset == "mamba" else seq(h)
    if reset == "mamba":
        return split(seq.mamba) + seq.ska(h) - h
    if reset == "ska" or (reset == "last2" and index in (37, 40)):
        return seq.mamba(h) + split(seq.ska) - h
    return seq(h)


def hidden(model, kind, ids, remat=False, reset="none", tail=2048):
    """Final hidden states [B,T,D]. Reset splits selected branches before the tail.

    Unsplit branches retain causal access across the split. These are interventions
    on recurrent memory, not model ablations. 'last2' targets SKA layers 37 and 40.
    """
    if kind not in WEIGHTS:
        raise ValueError(f"Unknown model {kind}")
    if ids.ndim != 2 or ids.shape[1] == 0:
        raise ValueError("Expected nonempty [batch, time] input")
    if reset != "none":
        if reset not in ("ska", "mamba", "both", "last2"):
            raise ValueError(f"Unknown intervention {reset}")
        if kind != "ska" or model.training or remat:
            raise ValueError("Resets are only defined for SKA evaluation without remat")
        if type(tail) is not int or not 0 < tail < ids.shape[1]:
            raise ValueError("The tail must leave a nonempty prefix and suffix")
    if kind != "ska":
        if remat:
            return _mamba_remat(model.backbone, ids)
        return model.backbone(ids)
    h = model.embed(ids)
    for idx, (seq, mlp) in enumerate(zip(model.seq_layers, model.mlp_layers, strict=True)):
        if remat:
            h = checkpoint(_pair, h, seq, mlp, use_reentrant=False)
        elif reset == "none":
            h = _pair(h, seq, mlp)
        else:
            h = mlp(_reset_layer(seq, h, idx, reset, tail))
    return model.norm_f(h)


def set_readout(model, kind, block):
    """Opt in to blocked value sums after a device-specific equivalence check."""
    if block not in (0, 64) or (kind != "ska" and block):
        raise ValueError("blocked value readout is for SKA only")
    if kind == "ska":
        targets = [layer.ska.ska for layer in model.seq_layers if hasattr(layer, "ska")]
        if len(targets) != 10 or not all(hasattr(x, "readout_block_size") for x in targets):
            raise ValueError("expected ten SKA operators")
        for layer in targets:
            layer.readout_block_size = block
