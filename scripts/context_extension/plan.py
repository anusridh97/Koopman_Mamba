"""Materialize the same windows once, before any architecture sees them."""

import argparse
import json
import hashlib
import random
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

BATCH = 524288
STAGES = ((16, 4096), (64, 8192), (128, 16384), (256, 32768), (512, 65536))
VOCAB = 128256
TOKENIZER = "NousResearch/Meta-Llama-3.1-8B"


def context(step):
    if not 1 <= step <= STAGES[-1][0]:
        raise ValueError("step must be in 1..512")
    return 2048 if step % 4 == 0 else next(n for end, n in STAGES if step <= end)


def bank(step):
    return 8192 if context(step) == 4096 else context(step)


def length(arm, step):
    if arm == "reset":
        return 2048
    if arm == "direct":
        return bank(step)
    if arm != "ladder":
        raise ValueError(arm)
    return context(step)


def rate(step, peak):
    # Stable branch can be extended without hindsight about the stopping point.
    return peak * min(1.0, step / 8) * max(0.1, 1.0 - 0.9 * max(0, step - 480) / 32)


def counts(steps):
    sizes = Counter(bank(step) for step in range(1, steps + 1))
    return {n: sizes[n] * (BATCH // n) for n in sorted(sizes)}


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_tokenizer(directory):
    """Identical tokenizer implementation for packing and both scoring paths."""
    from tokenizers import Tokenizer

    encoder = Tokenizer.from_file(str(directory / "tokenizer.json"))
    encoder.no_padding()
    encoder.no_truncation()
    if encoder.get_vocab_size() != VOCAB:
        raise ValueError("wrong tokenizer vocabulary")
    return encoder


def pack(src, out, steps, span, pairs, seed, tokenizer=None):
    """Publish the complete pack at once so a failed attempt can be retried."""
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".context-") as temp:
        dest = Path(temp) / "packed"
        _write_pack(src, dest, steps, span, pairs, seed, tokenizer)
        dest.rename(out)


def _write_pack(src, out, steps, span, pairs, seed, tokenizer):
    """Take one window per unique document, no padding, never cross an EOS.
    Input is curated text or tokenized documents. Validation and test use adjacent
    pairs of distinct documents for the unrelated-prefix control.
    """
    if steps < 1 or pairs < 1 or span < 2048 or span & (span - 1):
        raise ValueError("positive steps and pairs, power of two eval span >=2048")
    budget = {"train-" + str(n): (v, n) for n, v in counts(steps).items()}
    budget.update({split: (2 * pairs, span) for split in ("dev", "test")})
    out.mkdir(parents=True, exist_ok=False)
    seen, content = set(), set()
    meta = dict(
        version=1, seed=seed, steps=steps, span=span, pairs=pairs, tokenizer=TOKENIZER, files={}
    )
    encoder = None
    if tokenizer:
        meta["tokenizer_sha256"] = digest(tokenizer / "tokenizer.json")
    for tag, (num, length) in budget.items():
        filename = src / (tag + ".jsonl")
        target = out / (tag + ".bin")
        rng = random.Random(str(seed) + "/" + tag)
        with (
            filename.open() as lines,
            target.open("xb") as f,
            (out / (tag + ".ids")).open("x") as log,
        ):
            for i in range(num):
                line = lines.readline()
                if not line:
                    raise ValueError(f"{filename} needs {num} documents, found {i}")
                row = json.loads(line)
                doc = row["doc_id"]
                if "tokens" in row:
                    if row.get("tokenizer") != TOKENIZER or "text" in row:
                        raise ValueError(f"{doc}: tokenized input needs the matched tokenizer")
                    t = np.asarray(row["tokens"])
                else:
                    if not tokenizer:
                        raise ValueError("provide --tokenizer for raw text")
                    if encoder is None:
                        encoder = load_tokenizer(tokenizer)
                    t = np.asarray(encoder.encode(row["text"], add_special_tokens=False).ids)
                if not isinstance(doc, str) or not doc.strip():
                    raise ValueError("missing tokenizer or doc_id")
                if (
                    t.ndim != 1
                    or len(t) <= length
                    or t.dtype.kind not in "iu"
                    or t.min() < 0
                    or t.max() >= VOCAB
                ):
                    raise ValueError(f"{doc}: need >= {length + 1} valid integer tokens")
                if np.any(t >= 128000):
                    raise ValueError("strip special, BOS and EOS tokens before packing")
                t = t.astype("<u4")
                h = hashlib.sha256(t).hexdigest()
                start = rng.randrange(len(t) - length)
                w = t[start : start + length + 1]
                wh = hashlib.sha256(w).hexdigest()
                if doc in seen or h in content or wh in content:
                    raise ValueError("repeated doc id, document or window: " + doc)
                seen.add(doc)
                content.update((h, wh))
                w.tofile(f)
                print(json.dumps([doc, start, h, wh]), file=log)
        meta["files"][tag] = dict(
            rows=num, length=length, sha256=digest(target), index=digest(out / (tag + ".ids"))
        )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


class Corpus:
    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "manifest.json").read_text())
        if self.meta["version"] != 1 or self.meta["tokenizer"] != TOKENIZER:
            raise ValueError("unrecognized data format")
        self.signature = digest(self.path / "manifest.json")
        self.maps = {}

    def rows(self, tag):
        if tag not in self.maps:
            m = self.meta["files"][tag]
            file = self.path / (tag + ".bin")
            if digest(file) != m["sha256"] or digest(self.path / (tag + ".ids")) != m["index"]:
                raise ValueError("data hash differs from manifest")
            if file.stat().st_size != 4 * m["rows"] * (m["length"] + 1):
                raise ValueError("wrong size")
            self.maps[tag] = np.memmap(
                file, dtype="<u4", mode="r", shape=(m["rows"], m["length"] + 1)
            )
        return self.maps[tag]

    def batch(self, step, rank, world):
        n = bank(step)
        if world <= 0 or BATCH % (world * n) or not 0 <= rank < world:
            raise ValueError("rank count must divide the global sequence count")
        count = BATCH // n
        pos = sum(bank(s) == n for s in range(1, step)) * count
        rows = self.rows(f"train-{n}")[pos + rank : pos + count : world]
        if len(rows) != count // world:
            raise ValueError("incomplete batch")
        return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=64, choices=range(1, 513), metavar="1..512")
    p.add_argument("--span", type=int, default=32768)
    p.add_argument("--pairs", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--src", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--tokenizer", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            dict(
                tokens=a.steps * BATCH,
                train_rows=counts(a.steps),
                dev_rows=2 * a.pairs,
                test_rows=2 * a.pairs,
                eval_span=a.span,
            ),
            indent=2,
        )
    )
    if (a.src is None) != (a.out is None):
        p.error("use both --src and --out to write data")
    if a.src:
        pack(a.src, a.out, a.steps, a.span, a.pairs, a.seed, a.tokenizer)


def save_parity(path, kind, doc, loss, norm, logits):
    """Save a single native development reference without the document."""
    from identities import WEIGHTS

    if path is None:
        return
    ids = np.asarray(doc, dtype="<u4").reshape(-1)
    scores = np.asarray(logits, dtype=np.float32).reshape(-1)
    if (
        ids.size != 2049
        or scores.size != VOCAB
        or not np.isfinite(scores).all()
        or not np.isfinite([loss, norm]).all()
        or norm <= 0
    ):
        raise ValueError("invalid preflight parity values")
    with path.open("xb") as f:
        np.savez(
            f,
            kind=kind,
            base=WEIGHTS[kind],
            doc=hashlib.sha256(ids).hexdigest(),
            nll=float(loss),
            grad_norm=float(norm),
            logits=scores,
        )
