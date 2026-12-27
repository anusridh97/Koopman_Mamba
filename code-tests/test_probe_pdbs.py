"""CPU checks for the single-GPU and torchrun microbatch probe."""
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
import weakref

import pytest
import torch

from experimentation.training.task import ShardTask
from scripts import probe_pdbs as probe


_CONFIG = ["--model_config", "model_config.json"]


def test_matched_model_can_be_probed_without_materializing_a_run():
    argv = ["--model-from-run", "configs/runs/peer/ska-1p5b-matched.yaml",
            "--pdbs", "4", "--effective-batch", "256"]
    cfg = probe._model_config(probe._parse_args(argv, 8))
    assert (cfg.d_model, cfg.head_dim, cfg.ska_rank, cfg.ska_readout_block_size) == (1440, 180, 32, 0)
    other = probe._model_config(probe._parse_args(argv + ["--readout-block-size", "64"], 8))
    assert other.ska_readout_block_size == 64


def test_probe_plans():
    assert probe._parse_args(_CONFIG, 1).plans == [(1, 1), (2, 1), (4, 1)]
    args = probe._parse_args(_CONFIG + ["--pdbs", "4", "--effective-batch", "256",
                                       "--readout-block-size", "64", "--no-sync",
                                       "--gradient-as-bucket-view"], 8)
    assert args.plans == [(4, 8)]
    assert args.no_sync and args.gradient_as_bucket_view
    assert args.readout_block_size == 64


def test_nsight_capture_requires_a_single_size():
    assert probe._parse_args(_CONFIG + ["--pdbs", "2", "--nsys"], 8).nsys
    with pytest.raises(SystemExit):
        probe._parse_args(_CONFIG + ["--nsys"], 1)


@pytest.mark.parametrize("extra", [
    ["--pdbs", "1,2"], ["--pdbs", "0"], ["--pdbs", "3", "--effective-batch", "256"],
    ["--pdbs", "4", "--steps", "0"], ["--pdbs", "4", "--warmup", "0"],
])
def test_distributed_probe_rejects_invalid_plans_before_nccl(extra):
    with pytest.raises(SystemExit):
        probe._parse_args(_CONFIG + extra, 8)


def test_shard_batches_shift_once_and_partition_the_same_global_examples():
    single = probe._shard_batches(8, 1, 11, 100, 0, 1, "cpu")[0]
    for rank in range(2):
        batches = probe._shard_batches(2, 2, 11, 100, rank, 2, "cpu")
        for key in ("input_ids", "labels", "loss_weights"):
            actual = torch.cat([batch[key] for batch in batches])
            assert torch.equal(actual, single[key][rank::2])
    assert torch.equal(single["input_ids"][:, 1:], single["labels"][:, :-1])
    assert single["loss_weights"].dtype == torch.float32
    assert torch.all(single["loss_weights"] == 1)


class _ProbeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.1))
        self.local = False
        self.events = []
        self.last_logits = None

    @contextmanager
    def no_sync(self):
        self.local = True
        try:
            yield
        finally:
            self.local = False

    def forward(self, input_ids, labels, loss_weights):
        assert self.last_logits is None or self.last_logits() is None
        self.events.append(("forward", self.local))
        loss = self.scale * loss_weights.mean() * 0.5
        loss.register_hook(lambda _: self.events.append(("backward", self.local)))
        logits = input_ids.float()
        self.last_logits = weakref.ref(logits)
        return {"loss": loss, "logits": logits}


@pytest.mark.parametrize("defer,accum", [(False, 3), (True, 3), (True, 1)])
@pytest.mark.parametrize("annotate", [False, True])
def test_probe_uses_shard_loss_and_syncs_final_microbatch(monkeypatch, defer, accum, annotate):
    monkeypatch.setattr(torch.cuda.nvtx, "range", nullcontext)
    model = _ProbeModel()
    batches = probe._shard_batches(2, accum, 4, 32, 0, 1, "cpu")
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    norm = probe._step(model, ShardTask(), opt, batches, nullcontext(), defer, annotate=annotate)
    assert norm.item() == pytest.approx(0.5)
    assert model.scale.item() == pytest.approx(0.05)
    assert model.scale.grad is None
    assert model.events == [(op, defer and i < accum - 1)
                            for i in range(accum) for op in ("forward", "backward")]


@pytest.mark.parametrize("capture", [False, True])
def test_probe_reports_slowest_rank_and_resets_peak_after_warmup(monkeypatch, capture):
    args = SimpleNamespace(seq=4, warmup=2, steps=3, no_sync=False, nsys=capture)
    model = _ProbeModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    resets = []
    timeline = []

    @contextmanager
    def mark(name="capture"):
        timeline.append((name, len(model.events)))
        yield
        timeline.append((f"end_{name}", len(model.events)))

    monkeypatch.setattr(torch.cuda.profiler, "profile", mark)
    monkeypatch.setattr(torch.cuda.nvtx, "range", mark)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: timeline.append(("sync", len(model.events))))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: resets.append(len(model.events)))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 2**30)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 3 * 2**30)
    monkeypatch.setattr(probe.dist, "barrier", lambda: None)

    def reduce_max(metrics, op):
        timeline.append(("metrics", len(model.events)))
        assert op == probe.dist.ReduceOp.MAX
        peer = metrics.new_tensor([30., 2 * 2**30, 2 * 2**30, 5 * 2**30, 0.])
        metrics.copy_(torch.maximum(metrics, peer))

    monkeypatch.setattr(probe.dist, "all_reduce", reduce_max)
    stats = probe._measure(args, SimpleNamespace(vocab_size=32), model, opt, ShardTask(),
                           nullcontext(), 2, 2, 0, 2, "cpu")
    assert resets == [0, 8]
    assert stats == (10., 2., 3., 5.)
    if capture:
        # Two forward/backward pairs per update, a single optimizer range,
        # and no annotations for either warmup step or the metrics reduction.
        expected = [("sync", 8), ("capture", 8)]
        for update, start in enumerate((8, 12, 16), 1):
            expected.append((f"update_{update}", start))
            for i in (start, start + 2):
                expected.extend([("forward", i), ("end_forward", i + 1),
                                 ("backward", i + 1), ("end_backward", i + 2)])
            expected.extend([("optimizer", start + 4), ("end_optimizer", start + 4),
                             (f"end_update_{update}", start + 4)])
        assert timeline == expected + [("sync", 20), ("end_capture", 20), ("metrics", 20)]
    else:
        assert timeline == [("sync", 8), ("sync", 20), ("metrics", 20)]
