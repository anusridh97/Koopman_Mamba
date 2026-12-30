import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.ska30b import load

pytestmark = pytest.mark.correctness


def test_matched_snapshot_validation_and_strict_loading(tmp_path, monkeypatch):
    cfg = load.KoopmanLMConfig(
        d_model=1440, n_layers=43, vocab_size=128256, max_seq_len=2048,
        ska_n_heads=8, ska_rank=32, ska_power_K=1, ska_mode="parallel",
        ska_layer_indices=tuple(range(13, 41, 3)), ska_gamma_value=1.05,
        ska_inverse_cholesky=True, ska_chol_block_size=8)
    path = tmp_path / "step_58000"
    path.mkdir()
    meta = dict(cfg=cfg, cfg_hash=load.config_hash(cfg), step=58000,
                model_type="koopman", torch_version=torch.__version__)
    torch.save(meta, path / "meta.pt")
    torch.save({"0._orig_mod.weight": torch.ones(1, 1)}, path / "model.pt")
    monkeypatch.setattr(load, "KoopmanLM", lambda c: torch.nn.Sequential(
        torch.nn.Linear(1, 1, bias=False)))
    model, _, info = load.load_checkpoint(path, "cpu")
    assert not model.training and not model[0].weight.requires_grad
    assert model[0].weight.item() == 1 and info["estimated_tokens"] == 30_408_704_000
    torch.save({}, path / "model.pt")
    with pytest.raises(RuntimeError, match="Missing key"):
        load.load_checkpoint(path / "model.pt", "cpu")
    torch.save(dict(meta, step=56000), path / "meta.pt")
    with pytest.raises(ValueError, match="disagree"):
        load.load_checkpoint(path, "cpu")
    torch.save(dict(meta, cfg_hash="mismatch"), path / "meta.pt")
    with pytest.raises(ValueError, match="hash mismatch"):
        load.load_checkpoint(path, "cpu")


def test_replays_packed_holdout_shift_and_weights(tmp_path):
    cfg = SimpleNamespace(max_seq_len=4, vocab_size=128256)
    (tmp_path / "meta.json").write_text(json.dumps(dict(n_tokens=12, dtype="uint32")))
    np.arange(70000, 70012, dtype=np.uint32).tofile(tmp_path / "train.bin")
    batch, info = load.load_heldout(tmp_path, cfg, 2)
    assert batch["input_ids"][0, 0].item() == 70000
    assert batch["labels"][1].tolist() == [70005, 70006, 70007, 70008]
    assert torch.all(batch["loss_weights"] == 1)
    assert info == load.load_heldout(tmp_path, cfg, 2)[1]
    np.arange(12, dtype=np.uint8).tofile(tmp_path / "weights.bin")
    weighted, new = load.load_heldout(tmp_path, cfg, 2)
    assert weighted["loss_weights"].tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert new["batch_sha256"] != info["batch_sha256"]
    with pytest.raises(ValueError, match="complete"):
        load.load_heldout(tmp_path, cfg, 3)
    with pytest.raises(ValueError, match="aliases"):
        load.load_heldout(tmp_path, cfg, 2, tmp_path)
