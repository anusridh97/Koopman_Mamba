"""Compare two completed run.py --check-only outputs offline, using CUDA as reference."""

import argparse
import json
import math
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

from compare import METRICS
from identities import VAL, WEIGHTS
from plan import VOCAB, digest


def sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("invalid SHA256 digest")
    return value


def load_run(root, backend):
    run = json.loads((root / "run.json").read_text())
    config = run["config"]
    if config["backend"] != backend or config["_check"] is not True:
        raise ValueError(f"{root} must be a {backend} --check-only run")
    inputs = json.loads((root / "inputs.json").read_text())
    files = inputs["files"]
    # Use the original receipt keys. These paths need not exist on this host.
    if files[str(Path(config["val"]) / "train.bin")] != VAL:
        raise ValueError(f"{root} used a different validation shard")
    tokenizer = files[str(Path(config["tokenizer"]) / "tokenizer.json")]
    summary = json.loads((root / "summary.json").read_text())
    if (
        summary["check_only"] is not True
        or summary["validation_windows"] != 8
        or summary["training_tokens"] != 0
        or summary["dev_pairs"] != 2
        or set(summary["models"]) != set(WEIGHTS)
    ):
        raise ValueError(f"{root} is missing the expected check-only results")
    return (sha(inputs["data"]), sha(tokenizer), run["source"]), summary["models"]


def preflight(root, kind):
    path = root / f"{kind}.npz"

    # A compact offline copy can contain just the root-level files.
    receipt = root / kind / "preflight" / "done.json"
    if receipt.exists() and digest(path) != json.loads(receipt.read_text())["digest"]:
        raise ValueError(f"preflight receipt mismatch for {path}")
    with np.load(path, allow_pickle=False) as data:
        if data["kind"].item() != kind or data["base"].item() != WEIGHTS[kind]:
            raise ValueError(f"wrong model identity in {path}")
        doc = sha(data["doc"].item())
        nll = float(data["nll"].item())
        norm = float(data["grad_norm"].item())
        logits = data["logits"]
    if (
        not math.isfinite(nll)
        or nll < 0
        or not math.isfinite(norm)
        or norm <= 0
        or logits.dtype != np.float32
        or logits.shape != (VOCAB,)
        or not np.isfinite(logits).all()
        or not np.any(logits)
    ):
        raise ValueError(f"invalid preflight values in {path}")
    return doc, nll, norm, logits.astype(np.float64)


def compare(cuda, tpu):
    signature, ref = load_run(cuda, "cuda")
    other, got = load_run(tpu, "tpu")
    if signature != other:
        raise ValueError("pack, tokenizer or source digests differ")
    models = {}
    document = None
    for kind in WEIGHTS:
        doc, loss, norm, z = preflight(cuda, kind)
        doc2, loss2, norm2, z2 = preflight(tpu, kind)
        if doc != doc2 or (document is not None and doc != document):
            raise ValueError(f"{kind} preflight document mismatch")
        document = doc
        ppl, ppl2 = (float(rows[kind]["smoke_ppl"]) for rows in (ref, got))
        if not all(math.isfinite(x) and x > 0 for x in (ppl, ppl2)):
            raise ValueError(f"{kind} invalid validation perplexity")
        logits_rel = float(np.linalg.norm(z2 - z) / np.linalg.norm(z))
        # Express the intervals in the original units so the inclusive PPL
        # boundary is stable even when 1.01 - 1 rounds above .01.
        gates = dict(
            nll=loss - 0.005 < loss2 < loss + 0.005,
            logits=logits_rel < 0.02,
            grad_norm=0.95 * norm < norm2 < 1.05 * norm,
            smoke_ppl=0.99 * ppl <= ppl2 <= 1.01 * ppl,
        )
        a, b = (rows[kind]["probes"]["by_length"] for rows in (ref, got))
        dev = {n: {m: b[n][m][0] - a[n][m][0] for m in METRICS} for n in ("2048", "8192")}
        models[kind] = dict(
            passed=all(gates.values()),
            failed=[k for k, ok in gates.items() if not ok],
            nll_abs=abs(loss2 - loss),
            logits_rel_l2=logits_rel,
            grad_norm_rel=abs(norm2 - norm) / norm,
            smoke_ppl_rel=abs(ppl2 - ppl) / ppl,
            dev_tpu_minus_cuda=dev,
        )
    return dict(
        passed=all(row["passed"] for row in models.values()),
        data=signature[0],
        doc=document,
        models=models,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cuda_check_dir", type=Path)
    parser.add_argument("tpu_check_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        result = compare(args.cuda_check_dir, args.tpu_check_dir)
        print(json.dumps(result, allow_nan=False, indent=2))
    except (OSError, BadZipFile, TypeError, KeyError, ValueError, IndexError) as exc:
        parser.error(str(exc))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
