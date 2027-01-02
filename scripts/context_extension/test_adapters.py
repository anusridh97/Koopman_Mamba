"""Small CPU checks. Real checkpoint and GPU kernel parity require a separate run."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import adapters as a


class Stream(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale))

    def forward(self, h):
        return h + h.cumsum(1) * self.scale


class Parallel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mamba = Stream(0.1)
        self.ska = Stream(0.3)

    def forward(self, h):
        return self.mamba(h) + self.ska(h) - h


class TinySKA(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.embed = nn.Embedding(10, 3)
        self.seq_layers = nn.ModuleList([Stream(0.2), Parallel(), Stream(0.05)])
        self.mlp_layers = nn.ModuleList(nn.Linear(3, 3) for _ in self.seq_layers)
        self.norm_f = nn.LayerNorm(3)

    def forward(self, ids):
        h = self.embed(ids)
        for seq, mlp in zip(self.seq_layers, self.mlp_layers):
            h = mlp(seq(h))
        return self.norm_f(h)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Linear(3, 3)

    def forward(self, h, residual, inference_params=None):
        residual = h if residual is None else h + residual
        return self.mix(residual).sin(), residual


class Backbone(nn.Module):
    def __init__(self, fused):
        super().__init__()
        self.embedding = nn.Embedding(10, 3)
        self.layers = nn.ModuleList([Block(), Block(), Block()])
        self.norm_f = nn.LayerNorm(3)
        self.residual_in_fp32 = True
        self.fused_add_norm = fused

    def forward(self, ids):
        h, r = self.embedding(ids), None
        for layer in self.layers:
            h, r = layer(h, r)
        return self.norm_f(h + r)


@pytest.mark.parametrize("kind", ["ska", "mimo", "siso"])
def test_hidden_and_full_gradient_parity(monkeypatch, kind):
    torch.manual_seed(42)
    model = TinySKA() if kind == "ska" else nn.Module()
    if kind != "ska":
        model.backbone = Backbone(fused=kind == "siso")

    def fused(h, weight, bias, *, eps, residual, prenorm, residual_in_fp32, is_rms_norm):
        assert residual_in_fp32 and is_rms_norm and not prenorm
        return nn.functional.layer_norm(h + residual, (3,), weight, bias, eps)

    monkeypatch.setitem(
        sys.modules,
        "mamba_ssm.models.mixer_seq_simple",
        SimpleNamespace(RMSNorm=nn.LayerNorm, layer_norm_fn=fused),
    )
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    expected = (model if kind == "ska" else model.backbone)(ids)
    expected[:, -1, 0].sum().backward()
    grads = [p.grad.clone() for p in model.parameters()]
    if kind == "ska":
        assert model.embed.weight.grad[1].abs().sum() > 0  # gradient reaches the first token
    for remat in (False, True):
        model.zero_grad(set_to_none=True)
        got = a.hidden(model, kind, ids, remat=remat)
        torch.testing.assert_close(got, expected)
        got[:, -1, 0].sum().backward()
        for p, g in zip(model.parameters(), grads):
            torch.testing.assert_close(p.grad, g)


@torch.no_grad()
def test_resets():
    model = TinySKA().eval()
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    both = a.hidden(model, "ska", ids, reset="both", tail=2)
    torch.testing.assert_close(both[:, -2:], model(ids[:, -2:]))
    h = torch.ones(2, 5, 1)
    seq = Parallel()
    for index, reset, expected in (
        (13, "last2", 2.6),
        (37, "last2", 1.7),
        (40, "last2", 1.7),
        (13, "ska", 1.7),
        (13, "mamba", 2.3),
        (13, "both", 1.4),
    ):
        got = a._reset_layer(seq, h, index, reset, tail=2)
        torch.testing.assert_close(got[:, :3], seq(h)[:, :3])
        torch.testing.assert_close(got[:, 3], torch.full_like(got[:, 3], expected))
    for kind, reset, tail in (
        ("mimo", "ska", 2),
        ("ska", "none-typo", 2),
        ("ska", "mamba", 0),
        ("ska", "both", 5),
    ):
        with pytest.raises(ValueError):
            a.hidden(model, kind, ids, reset=reset, tail=tail)
    with pytest.raises(ValueError, match="evaluation"):
        a.hidden(model.train(), "ska", ids, reset="ska", tail=2)


def test_archived_ska_guard_and_strict_load(tmp_path, monkeypatch):
    from koopman_lm.config import KoopmanLMConfig, config_hash

    cfg = KoopmanLMConfig(
        d_model=1440,
        n_layers=43,
        vocab_size=128256,
        max_seq_len=2048,
        ska_n_heads=8,
        ska_rank=32,
        ska_power_K=1,
        ska_ridge=0.008,
        ska_mode="parallel",
        ska_layer_indices=tuple(range(13, 41, 3)),
        ska_inverse_cholesky=True,
        ska_gamma_value=1.05,
    )
    conf_hash = config_hash(cfg)
    object.__setattr__(cfg, "ska_layer_indices", list(cfg.ska_layer_indices))
    for name in ("ska_chol_block_size", "ska_readout_block_size"):
        object.__delattr__(cfg, name)
    meta = dict(
        model_type="koopman",
        cfg=cfg,
        cfg_hash=conf_hash,
        step=190734,
        torch_version=torch.__version__,
    )
    torch.save(meta, tmp_path / "meta.pt")
    file = tmp_path / "model.pt"
    raw = TinySKA()
    state = {
        k.replace("mlp_layers.0.", "mlp_layers.0._orig_mod."): v
        for k, v in raw.state_dict().items()
    }
    torch.save(state, file)
    with pytest.raises(ValueError, match="SHA256"):
        a.load("ska", tmp_path, "cpu")
    monkeypatch.setitem(
        sys.modules, "koopman_lm.models.koopman_lm", SimpleNamespace(KoopmanLM=TinySKA)
    )
    monkeypatch.setitem(a.WEIGHTS, "ska", hashlib.sha256(file.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="FP32 parameters"):
        a.load("ska", tmp_path, "cpu")
    monkeypatch.setitem(a.PARAMS, "ska", sum(p.numel() for p in raw.parameters()))
    loaded = a.load("ska", tmp_path, "cpu")
    torch.testing.assert_close(loaded.state_dict(), raw.state_dict())
    del state["embed.weight"]
    torch.save(state, file)
    monkeypatch.setitem(a.WEIGHTS, "ska", hashlib.sha256(file.read_bytes()).hexdigest())
    with pytest.raises(RuntimeError, match="Missing key"):
        a.load("ska", tmp_path, "cpu")
    for override, message in ((dict(step=58000), "190734"), (dict(cfg_hash="bad"), "hash")):
        torch.save({**meta, **override}, tmp_path / "meta.pt")
        with pytest.raises(ValueError, match=message):
            a.load("ska", tmp_path, "cpu")
    object.__setattr__(cfg, "max_seq_len", 8192)
    torch.save({**meta, "cfg_hash": config_hash(cfg)}, tmp_path / "meta.pt")
    with pytest.raises(ValueError, match="max_seq_len"):
        a.load("ska", tmp_path, "cpu")


@pytest.mark.parametrize("kind", ["mimo", "siso"])
def test_mamba_release_config_and_source(monkeypatch, tmp_path, kind):
    mimo = kind == "mimo"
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
    cfg = dict(
        d_model=2048,
        d_intermediate=3824 if mimo else 4096,
        ssm_cfg=ssm,
        n_layer=24,
        vocab_size=128256,
        attn_layer_idx=[],
        rms_norm=True,
        fused_add_norm=not mimo,
        residual_in_fp32=True,
        tie_embeddings=True,
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    assert a._mamba_config(kind, path) == cfg
    weights = tmp_path / "pytorch_model.bin"
    raw = Backbone(fused=not mimo).bfloat16()
    torch.save({"state_dict": raw.state_dict()}, weights)
    monkeypatch.setitem(a.WEIGHTS, kind, hashlib.sha256(weights.read_bytes()).hexdigest())
    monkeypatch.setitem(a.PARAMS, kind, sum(p.numel() for p in raw.parameters()))
    monkeypatch.setattr(a, "_build_mamba", lambda k, conf, device: Backbone(conf["fused_add_norm"]))
    loaded = a.load(kind, tmp_path, "cpu")
    torch.testing.assert_close(loaded.state_dict(), raw.float().state_dict())
    ssm["is_mimo"] = not mimo
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="is_mimo"):
        a.load(kind, tmp_path, "cpu")
    for head, changes in (("old", ""), (a.UPSTREAM, "M mamba3.py"), (a.UPSTREAM, "")):
        monkeypatch.setattr(
            a.subprocess, "check_output", lambda argv, text: head if "HEAD" in argv else changes
        )
        if changes or head != a.UPSTREAM:
            with pytest.raises(RuntimeError, match="state-spaces"):
                a._check_upstream(tmp_path / "mamba_ssm/models/mixer_seq_simple.py")
        else:
            a._check_upstream(tmp_path / "mamba_ssm/models/mixer_seq_simple.py")
