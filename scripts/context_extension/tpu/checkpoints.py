"""Packed, memory-mappable FP32 model and Adam state for JAX. Single-host I/O."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
from plan import digest


def embedding(kind):
    return "embed.weight" if kind == "ska" else "backbone.embedding.weight"


def layout(kind):
    if kind == "ska":
        from ska import ska_shapes, ska_pack_spec

        return ska_shapes(), ska_pack_spec()
    from mamba3 import mamba3_shapes, mamba3_pack_spec

    return mamba3_shapes(kind), mamba3_pack_spec(kind)


def packed_layout(shapes, spec):
    remaining = set(shapes)
    result = {}
    for key, names in spec.items():
        if not names or key in result:
            raise ValueError("invalid stack")
        for n in names:
            if n not in remaining or shapes[n] != shapes[names[0]]:
                raise ValueError(f"duplicate or incompatible stack member {n}")
            remaining.remove(n)
        result[key] = (len(names), *shapes[names[0]])
    if result.keys() & remaining:
        raise ValueError("stacked name overlaps a single tensor")
    return {**result, **{k: shapes[k] for k in sorted(remaining)}}


def write_tree(dest, metadata, groups):
    """Stream each tensor, publish only after the last array is complete."""
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".export-") as work:
        temp = Path(work) / "payload"
        temp.mkdir()
        records = {}
        for group, items in groups.items():
            records[group] = {}
            for i, (name, value) in enumerate(items):
                if name in records[group]:
                    raise ValueError("duplicate tensor")
                path = temp / f"{group}-{i:04}.npy"
                array = np.asarray(value, dtype=np.float32)
                if not np.isfinite(array).all():
                    raise FloatingPointError(f"non-finite tensor {name}")
                with path.open("xb") as f:
                    np.save(f, array, allow_pickle=False)
                    f.flush()
                    os.fsync(f.fileno())
                records[group][name] = dict(
                    shape=list(array.shape), file=path.name, sha256=digest(path)
                )
                del array, value
        manifest = dict(metadata, version=1, tensors=records)
        with (temp / "manifest.json").open("x") as f:
            json.dump(manifest, f, sort_keys=True, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        temp.rename(dest)


def inspect(path):
    m = json.loads((Path(path) / "manifest.json").read_text())
    if m.get("version") != 1:
        raise ValueError("unrecognized checkpoint format")
    return m


def read_tree(path, group, expected, transfer=lambda k, v: v):
    path = Path(path)
    entries = inspect(path)["tensors"][group]
    if set(entries) != set(expected):
        raise ValueError(f"mismatched {group} names {set(entries) ^ set(expected)}")
    out = {}
    for k, rec in entries.items():
        file = path / rec["file"]
        if file.resolve().parent != path.resolve() or digest(file) != rec["sha256"]:
            raise ValueError(f"invalid file or digest for {k}")
        x = np.load(file, mmap_mode="r", allow_pickle=False)
        if tuple(expected[k]) != x.shape or list(x.shape) != rec["shape"] or x.dtype != np.float32:
            raise ValueError(f"shape/dtype mismatch {k}")
        out[k] = transfer(k, x)
    return out
