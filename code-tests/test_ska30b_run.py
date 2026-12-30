"""CPU integration replay. The only substituted compute is Mamba and the CUDA-only core."""
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from koopman_lm.config import KoopmanLMConfig
from koopman_lm.kernels import chol_block
from koopman_lm.kernels.chol_stats import CholStats
from koopman_lm.modules.seq import ska_block
from scripts.ska30b import __main__ as cli
from scripts.ska30b.hooks import CASES
from scripts.ska30b.report import compare, report
from scripts.ska30b.run import _check_guards, evaluate

pytestmark = pytest.mark.correctness


def test_replay_and_report(tmp_path, monkeypatch):
    class Peer(nn.Identity):
        _ablate = False

    class Mini(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = KoopmanLMConfig(
                n_layers=41, d_model=64, ska_layer_indices=(37, 40), ska_mode="parallel",
                ska_n_heads=2, ska_rank=32, ska_power_K=1, ska_gamma_value=1.05,
                ska_inverse_cholesky=True, ska_chol_block_size=8, ska_readout_block_size=64,
                ska_backend="pytorch", ska_layerscale_init=0.5)
            self.seq_layers = nn.ModuleList(
                ska_block.MambaSKAParallelBlock(self.cfg) if i in (37, 40) else nn.Identity()
                for i in range(41))
            self.embed = nn.Embedding(16, 64)
            self.read = nn.Linear(64, 16)

        def forward(self, input_ids, labels, loss_weights):
            x = self.embed(input_ids)
            for layer in self.seq_layers:
                x = layer(x)
            ce = nn.functional.cross_entropy(self.read(x).transpose(1, 2), labels, reduction="none")
            w = loss_weights * (labels != -100)
            return {"loss": (ce * w).sum() / w.sum()}

    def cpu_core(x, q, ridge, size):
        flags = chol_block._boundary(chol_block._tiles(x, size),
                                     chol_block._tiles(chol_block._previous(x), size), ridge)[-1]
        chol_block.record_fallback(int(flags.sum()), flags.numel())
        return chol_block._reference(x, q, ridge)

    monkeypatch.setattr(ska_block, "Mamba2Block", Peer)
    monkeypatch.setattr(chol_block, "cuda_chol_core", cpu_core)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Mini().eval()
        ids = torch.randint(0, 16, (2, 128))
    batch = dict(input_ids=ids, labels=ids.clone(), loss_weights=torch.ones_like(ids).float())
    batch["labels"][0, 0] = -100
    batch["loss_weights"][1] *= 2
    results = evaluate(model, batch, torch.device("cpu"), tmp_path, probes=2, chunks=1)
    losses, weights, rows, diff = results
    assert weights == [127, 256] and diff == 0
    assert tuple(losses) == CASES and len(rows) == 4
    assert losses["baseline"] != losses["off_37_40"]
    assert losses["baseline"] != losses["gamma1_37_40"]
    manifest = dict(checkpoint=dict(step=58000, estimated_tokens=30408704000),
                    data=dict(sequences=2, length=128), probes=2)
    report(tmp_path, manifest, *results)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["layers"]["37"]["blocks"] == 32
    assert len((tmp_path / "losses.jsonl").read_text().splitlines()) == 15
    assert "off_37_40" in (tmp_path / "report.md").read_text()
    with pytest.raises(RuntimeError, match="disagree"):
        _check_guards(rows, CholStats())


def test_weighted_change():
    scores = compare(dict(baseline=[1., 2.], off=[2., 1.]), [3., 1.])
    assert scores["off"]["delta"] == .5
    assert scores["off"]["ci95"] == [-1., 1.]


def test_isolation(tmp_path, monkeypatch):
    step = tmp_path / "run" / "step_58000"
    step.mkdir(parents=True)
    (step.parent / "resume.pt").touch()
    args = SimpleNamespace(output=step.parent / "eval", checkpoint=step,
                           heldout=step, train_dir=None)
    with pytest.raises(ValueError, match="training run"):
        cli.check_paths(args)
    args.output = step / "eval"
    with pytest.raises(ValueError, match="outside"):
        cli.check_paths(args)
    args.output = tmp_path
    with pytest.raises(FileExistsError):
        cli.check_paths(args)
    monkeypatch.setenv("WORLD_SIZE", "32")
    with pytest.raises(RuntimeError, match="single-task"):
        cli.check_process()
    gpu = SimpleNamespace(device_count=lambda: 1, get_device_properties=lambda i:
                          SimpleNamespace(uuid="abc", name="H100"))
    api = SimpleNamespace(cuda=gpu, distributed=SimpleNamespace(is_initialized=lambda: False))
    monkeypatch.setattr(cli.subprocess, "check_output", lambda *a, **k: "987654321\n")
    with pytest.raises(RuntimeError, match="compute processes"):
        cli.check_gpu(api)


def test_submit_freezes_only_required_files(tmp_path, monkeypatch):
    import os
    import subprocess
    from scripts.ska30b.submit import submit

    repo = tmp_path / "checkout"
    repo.mkdir()
    monkeypatch.chdir(repo)
    (repo / "scripts").mkdir()
    (repo / "scripts/ska30b.sbatch").write_text("#!/bin/bash\n")
    subprocess.run(["git", "init", "-q"], check=True)
    subprocess.run(["git", "add", "scripts"], check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                    "commit", "-qm", "test"], check=True)
    sbatch = tmp_path / "sbatch"
    sbatch.write_text('#!/bin/sh\necho 98432\n')
    sbatch.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    step = tmp_path / "run" / "step_58000"
    step.mkdir(parents=True)
    for f in ("model.pt", "meta.pt", "resume.pt"):
        (step / f).write_text(f)
    shard = tmp_path / "val"
    shard.mkdir()
    for f in ("train.bin", "meta.json"):
        (shard / f).write_text(f)
    out = tmp_path / "job"
    args = SimpleNamespace(checkpoint=step, heldout=shard, train_dir=None,
                           sequences=2, probes=1, chunks=4, output=out)
    submit(args, cli.check_paths(args))
    snap = out / "snapshot" / step.name
    assert sorted(f.name for f in snap.iterdir()) == ["meta.pt", "model.pt"]
    assert not (step / "model.pt").samefile(snap / "model.pt")
    assert (out / "source/scripts/ska30b.sbatch").is_file()
    assert (out / "job.txt").read_text().strip() == "98432"
    cmd = json.loads((out / "submission.json").read_text())["command"]
    assert str(snap) in cmd and str(step) not in cmd and "--submit" not in cmd
    with pytest.raises(FileExistsError):
        cli.check_paths(args)
