"""CPU conversion from an original, checksum-verified 1.5B checkpoint to stacked JAX arrays."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
from plan import digest
from adapters import PARAMS, WEIGHTS, _ska_config, _mamba_config
from checkpoints import embedding, layout, packed_layout, write_tree


def normalize(state, kind, shapes):
    raw = state.get("state_dict", state)
    tensors = {k.replace("._orig_mod.", "."): v for k, v in raw.items()}
    if len(tensors) != len(raw):
        raise ValueError("duplicate normalized tensor names")
    if "lm_head.weight" in tensors:
        if not torch.equal(tensors.pop("lm_head.weight"), tensors[embedding(kind)]):
            raise ValueError("expected tied vocabulary weights")
    for name in list(tensors):
        if kind == "ska" and name.endswith((".ska.ska.eta", ".ska.ska.ssn_gamma")):
            number = 1.0 if name.endswith(".eta") else 1.05
            if not torch.allclose(tensors.pop(name).float(), torch.tensor(number)):
                raise ValueError(f"unexpected fixed buffer {name}")
    if tensors.keys() != shapes.keys():
        raise ValueError(f"unmapped or missing network parameters: {set(tensors) ^ set(shapes)}")
    for k, t in tensors.items():
        if tuple(t.shape) != tuple(shapes[k]) or not t.is_floating_point():
            raise ValueError(f"unexpected {k}: {t.shape} {t.dtype}")
    return tensors


def stack(tensors, spec, shapes):
    for name in packed_layout(shapes, spec):
        if name in spec:
            yield name, np.stack([tensors[k].detach().float().numpy() for k in spec[name]])
        else:
            yield name, tensors[name].detach().float().numpy()


def convert(kind, base, out):
    if kind == "ska":
        _ska_config(base / "meta.pt")
        file = base / "model.pt"
    else:
        _mamba_config(kind, base / "config.json")
        file = base / "pytorch_model.bin"
    if digest(file) != WEIGHTS[kind]:
        raise ValueError("unexpected original weights")
    data = torch.load(file, map_location="cpu", mmap=True, weights_only=True)
    shapes, spec = layout(kind)
    tensors = normalize(data, kind, shapes)
    count = sum(t.numel() for t in tensors.values())
    if count != PARAMS[kind]:
        raise ValueError(f"wrong parameter count {count}")
    meta = dict(kind=kind, base_sha256=WEIGHTS[kind], step=0, arm="base", params=count)
    write_tree(out, meta, {"model": stack(tensors, spec, shapes)})
    print(f"Verified and converted {count:,} parameters. Wrote {out}/manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=tuple(PARAMS), required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    convert(args.kind, args.base, args.out)
