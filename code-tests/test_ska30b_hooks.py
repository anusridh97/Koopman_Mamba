"""CPU tests for the offline SKA intervention and measurements."""
import pytest
import torch
from torch import nn

from koopman_lm.config import KoopmanLMConfig
from koopman_lm.modules.seq import ska_block
from scripts.ska30b.hooks import CASES, ablation, capture, ska_blocks

pytestmark = pytest.mark.correctness


class _Mamba(nn.Module):
    """The real parallel wrapper with a deterministic stand-in for mamba_ssm."""
    _ablate = False

    def __init__(self, cfg):
        super().__init__()

    def forward(self, x):
        return x if self._ablate else x + 2


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(ska_block, "Mamba2Block", _Mamba)
    net = nn.Module()
    net.cfg = KoopmanLMConfig(
        n_layers=41, d_model=16, ska_layer_indices=(34, 37, 40), ska_mode="parallel",
        ska_n_heads=2, ska_rank=8, ska_power_K=1, ska_gamma_value=1.05,
        ska_inverse_cholesky=True, ska_backend="pytorch", ska_layerscale_init=0.125,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        net.seq_layers = nn.ModuleList(
            ska_block.MambaSKAParallelBlock(net.cfg) if i in net.cfg.ska_layer_indices
            else nn.Identity() for i in range(net.cfg.n_layers)
        )
    return net.eval()


@torch.no_grad()
def test_all_cases_restore_even_on_exception(model):
    blocks = ska_blocks(model)
    assert set(CASES) == {"baseline", "gamma1_37", "gamma1_40", "gamma1_37_40",
                          "off_37", "off_40", "off_37_40"}
    before = {k: v.clone() for k, v in model.state_dict().items()}
    x = torch.ones(1, 8, 16)
    for name in CASES:
        with pytest.raises(RuntimeError, match="intentional"):
            with ablation(model, name):
                for layer, block in blocks.items():
                    affected = str(layer) in name.split("_")[1:]
                    off = affected and name.startswith("off")
                    gamma = 1.0 if affected and name.startswith("gamma1") else 1.05
                    assert block.ska._resolve_gamma() == gamma
                    assert block._ablate is off
                    assert not model.seq_layers[layer].mamba._ablate
                    if off:
                        assert torch.equal(model.seq_layers[layer](x), x + 2)
                raise RuntimeError("intentional")
        for block in blocks.values():
            assert not block._ablate and block.ska._resolve_gamma() == 1.05
        assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


@torch.no_grad()
def test_capture_is_observational_and_scoped(model):
    block = ska_blocks(model)[37]
    x = torch.randn(1, 12, 16)
    expected = block(x)
    seen = []

    def probe(i, module, h):
        seen.append(i)
        assert module is block.ska and torch.equal(h, block.norm(x))
        return torch.zeros_like(h)  # must not become the SKA input

    with capture(model, probe) as rows:
        assert torch.equal(block(x), expected)
    assert seen == [37]
    row, = rows
    assert row["layer"] == 37 and row["tokens"] == 12
    assert row["residual_delta"] == (expected - x).norm(dim=-1).mean().item()
    assert row["layerscale_gain"] == pytest.approx(0.125)
    assert 0 < row["post_top1_share"] <= row["post_top10_share"] <= 1
    assert row["projection_gain"] * row["pre_proj_norm"] == pytest.approx(row["pre_scale_norm"])
    with ablation(model, "gamma1_37"):
        torch.testing.assert_close(block.ska(block.norm(x)) * 1.05, expected - x)
    assert seen == [37] and len(rows) == 1

    def fail(*_):
        raise RuntimeError("probe error")

    with pytest.raises(RuntimeError, match="probe error"), capture(model, fail):
        block(x)
    assert torch.equal(block(x), expected)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
