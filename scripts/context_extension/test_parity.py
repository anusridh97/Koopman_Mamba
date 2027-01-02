"""Synthetic offline receipts for the CUDA vs TPU numerical parity gate."""

import json

import numpy as np
import pytest

import parity
from compare import METRICS
from identities import VAL, WEIGHTS
from plan import VOCAB


def save(root, kind="ska", **changes):
    logits = np.zeros(VOCAB, np.float32)
    logits[0] = 100
    values = dict(
        kind=kind, base=WEIGHTS[kind], doc="d" * 64, nll=2.0, grad_norm=10.0, logits=logits
    )
    np.savez(root / f"{kind}.npz", **{**values, **changes})


@pytest.fixture
def roots(tmp_path):
    for backend in ("cuda", "tpu"):
        root = tmp_path / backend
        root.mkdir()
        config = dict(
            backend=backend, _check=True, val=f"/{backend}/val", tokenizer=f"/{backend}/tok"
        )
        run = dict(config=config, source={"run.py": "a" * 64})
        inputs = dict(
            data="b" * 64,
            files={f"/{backend}/val/train.bin": VAL, f"/{backend}/tok/tokenizer.json": "c" * 64},
        )
        row = {m: [0.0, 0.0, 0.0] for m in METRICS}
        by_length = {"2048": row, "8192": row}
        summary = dict(
            check_only=True,
            training_tokens=0,
            validation_windows=8,
            dev_pairs=2,
            models={k: dict(smoke_ppl=10.0, probes=dict(by_length=by_length)) for k in WEIGHTS},
        )
        for file, value in (("run", run), ("inputs", inputs), ("summary", summary)):
            (root / f"{file}.json").write_text(json.dumps(value))
        for k in WEIGHTS:
            save(root, k)
    return tmp_path / "cuda", tmp_path / "tpu"


def test_cli_and_thresholds(roots, capsys):
    cuda, tpu = roots
    path = tpu / "summary.json"
    summary = json.loads(path.read_text())
    row = summary["models"]["mimo"]
    row["smoke_ppl"] = 10.1
    row["probes"]["by_length"]["8192"]["acc8"][0] = 0.25
    path.write_text(json.dumps(summary))
    assert parity.main([str(cuda), str(tpu)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["models"]["mimo"]["dev_tpu_minus_cuda"]["8192"]["acc8"] == 0.25

    row["smoke_ppl"] = 10.101
    path.write_text(json.dumps(summary))
    logits = np.zeros(VOCAB, np.float32)
    logits[:2] = [100, 2]
    save(tpu, nll=2.005, grad_norm=9.5, logits=logits)
    assert parity.main([str(cuda), str(tpu)]) == 1
    models = json.loads(capsys.readouterr().out)["models"]
    assert models["ska"]["failed"] == ["nll", "logits", "grad_norm"]
    assert models["mimo"]["failed"] == ["smoke_ppl"]
    assert models["siso"]["passed"]


@pytest.mark.parametrize(
    "changes",
    [
        dict(base="f" * 64),
        dict(doc="e" * 64),
        dict(nll=float("nan")),
        dict(grad_norm=0.0),
        dict(logits=np.ones(2, np.float32)),
        dict(logits=np.array([object()], dtype=object)),
    ],
)
def test_reject_invalid_vectors(roots, changes):
    save(roots[1], **changes)
    with pytest.raises(ValueError):
        parity.compare(*roots)


def test_reject_swapped_backends_and_unmatched_packs(roots):
    with pytest.raises(ValueError, match="check-only"):
        parity.compare(*reversed(roots))
    path = roots[1] / "inputs.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "data": "e" * 64}))
    with pytest.raises(ValueError, match="digests"):
        parity.compare(*roots)


def test_reject_changed_vector_if_receipts_present(roots):
    folder = roots[1] / "ska" / "preflight"
    folder.mkdir(parents=True)
    (folder / "done.json").write_text(json.dumps({"digest": "0" * 64}))
    with pytest.raises(ValueError, match="receipt mismatch"):
        parity.compare(*roots)
