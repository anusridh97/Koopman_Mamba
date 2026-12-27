"""CPU checks for the opt-in rank-32 Cholesky path and benchmark CLI."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from experimentation.run.resolve import load_materialized_spec, resolve_run_spec, to_flat_dict
from experimentation.run.spec import group_id, run_id
from koopman_lm.config import config_hash, identity_payload
from koopman_lm.kernels import inverse_cholesky
from koopman_lm.modules.seq.ska import SKAModule
from koopman_lm.modules.seq.ska_block import SKABlock
from scripts import probe_pdbs

pytestmark = pytest.mark.correctness
PEER = Path(__file__).resolve().parents[1] / "configs/runs/peer"
BASE = PEER / "ska-1p5b-matched.yaml"
READOUT = PEER / "ska-1p5b-matched-block64.yaml"
CHOL = PEER / "ska-1p5b-matched-chol8.yaml"


@pytest.mark.parametrize("path", [BASE, READOUT])
def test_archived_spec_keeps_per_token_factorization(path, tmp_path):
    spec = resolve_run_spec(path)
    assert spec.model.ska_chol_block_size == 0
    assert "ska_chol_block_size" not in identity_payload(spec.model)
    flat = to_flat_dict(spec)
    flat["model"].pop("ska_chol_block_size")
    archived = tmp_path / "spec.yaml"
    archived.write_text(yaml.safe_dump(flat))
    with pytest.warns(DeprecationWarning, match="ska_chol_block_size"):
        assert load_materialized_spec(archived) == spec


def test_child_spec_changes_only_cholesky_and_name():
    base = resolve_run_spec(READOUT)
    child = resolve_run_spec(CHOL)
    assert child == replace(base, name=CHOL.stem, model=replace(base.model, ska_chol_block_size=8))
    assert child.runtime.ddp_no_sync and child.runtime.ddp_gradient_as_bucket_view
    # Compare with the same name so that the name cannot account for a new ID.
    enabled = replace(base, model=child.model)
    assert config_hash(enabled.model) != config_hash(base.model)
    assert group_id(enabled) != group_id(base) and run_id(enabled) != run_id(base)


@pytest.mark.parametrize("path,chol,readout", [(BASE, 0, 0), (READOUT, 0, 64), (CHOL, 8, 64)])
def test_block_forwards_both_scheduling_controls(path, chol, readout, monkeypatch):
    calls = []

    def capture(x, q, v, ridge, k, *, chol_block_size, readout_block_size):
        calls.append((chol_block_size, readout_block_size))
        assert x.shape[-1] == 32 and k == 1 and ridge == 0.008
        assert x.dtype == q.dtype == v.dtype == torch.float32
        return torch.zeros_like(v)

    monkeypatch.setattr(inverse_cholesky, "ska_exact_inverse_cholesky", capture)
    cfg = replace(resolve_run_spec(path).model, d_model=64, ska_n_heads=2)
    block = SKABlock(cfg)
    block(torch.randn(1, 3, cfg.d_model))
    assert calls == [(chol, readout)]


@pytest.mark.parametrize("key,bad", [
    ("chol_block_size", False), ("chol_block_size", 8.0), ("chol_block_size", -1),
    ("chol_block_size", 32), ("inverse_cholesky", False), ("precision", "fp64"),
    ("rank", 24), ("power_K", 2), ("prefix_scan", True),
])
def test_incompatible_settings_rejected_in_config_and_module(key, bad):
    with pytest.raises(ValueError, match="chol_block_size|ska_prefix_scan"):
        replace(resolve_run_spec(CHOL).model, **{"ska_" + key: bad})
    kwargs = dict(rank=32, power_K=1, inverse_cholesky=True, chol_block_size=8)
    kwargs[key] = bad
    with pytest.raises(ValueError, match="chol_block_size"):
        SKAModule(d_model=64, n_heads=2, **kwargs)


@pytest.mark.parametrize("size", [None, 0, 4, 8, 16])
def test_probe_respects_config_and_explicit_override(size):
    argv = ["--model-from-run", str(CHOL), "--pdbs", "2"]
    if size is not None:
        argv += ["--chol-block-size", str(size)]
    cfg = probe_pdbs._model_config(probe_pdbs._parse_args(argv, world=8))
    assert cfg == replace(resolve_run_spec(CHOL).model, ska_chol_block_size=8 if size is None else size)


def test_probe_rejects_unavailable_tile_before_cuda():
    with pytest.raises(SystemExit):
        probe_pdbs._parse_args(["--model-from-run", str(BASE), "--pdbs", "2",
                                "--chol-block-size", "7"], world=8)
