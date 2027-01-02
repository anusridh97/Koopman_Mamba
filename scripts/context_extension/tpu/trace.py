"""Lower a complete training step to StableHLO without weights or accelerator jobs."""

import argparse
from functools import partial
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from plan import BATCH
import engine
from checkpoints import layout, packed_layout


def trace(kind, length, mesh, block=128, tile=512, micro_tokens=8192, compile_tpu=False):
    if compile_tpu and mesh.devices.flat[0].platform != "tpu":
        raise RuntimeError("--compile-tpu needs an actual TPU host")
    shapes, stack = layout(kind)
    dims = packed_layout(shapes, stack)
    specs = engine.partition(dims, mesh)

    def tensor(shape, spec, dtype=jnp.float32):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, spec))

    weights = {k: tensor(shape, specs[k]) for k, shape in dims.items()}
    if (
        length < 2048
        or length > 65536
        or length & (length - 1)
        or BATCH % (mesh.size * max(micro_tokens, length))
    ):
        raise ValueError(
            "choose a power-of-two window and local device count dividing the global batch"
        )
    micro = max(1, micro_tokens // length)
    x = tensor(
        (mesh.size, BATCH // (mesh.size * micro * length), micro, length), P("dp"), jnp.int32
    )
    step = engine.update_function(
        partial(engine.objective, kind, block=block, tile=tile),
        mesh,
        specs,
        engine.decay_mask(shapes, stack),
    )
    lowered = step.lower(
        weights, weights, weights, x, x, tensor((), P(), jnp.int32), tensor((), P())
    )
    hlo = lowered.as_text()
    record = dict(
        kind=kind,
        length=length,
        devices=mesh.size,
        block=block,
        tile=tile,
        micro_tokens=micro_tokens,
        parameters=sum(map(math.prod, dims.values())),
        stacked_arrays=len(dims),
        stablehlo_chars=len(hlo),
        all_gathers=hlo.count("stablehlo.all_gather"),
        reduce_scatters=hlo.count("stablehlo.reduce_scatter"),
        compiled=compile_tpu,
        executed=False,
    )
    if compile_tpu:
        compiled = lowered.compile()
        memory = compiled.memory_analysis()
        if memory is not None:
            record["xla_bytes"] = {
                k: int(getattr(memory, k))
                for k in (
                    "argument_size_in_bytes",
                    "output_size_in_bytes",
                    "temp_size_in_bytes",
                    "alias_size_in_bytes",
                )
                if getattr(memory, k, None) is not None
            }
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--kind", choices=["ska", "siso", "mimo"])
    p.add_argument(
        "--compile-tpu",
        action="store_true",
        help="Compile for local TPU and report XLA memory estimates. No updates.",
    )
    p.add_argument("--devices", choices=(1, 2, 4, 8), type=int)
    p.add_argument("--block", choices=(64, 128, 256), type=int, default=128)
    p.add_argument("--tile", choices=(128, 256, 512, 1024), type=int, default=512)
    p.add_argument("--micro-tokens", choices=(2048, 4096, 8192, 16384), type=int, default=8192)
    a = p.parse_args()
    devices = jax.local_devices()
    if a.devices and a.devices > len(devices):
        p.error("requested devices unavailable")
    mesh = engine.device_mesh(devices[: a.devices])
    for kind in [a.kind] if a.kind else ["ska", "mimo", "siso"]:
        print(
            json.dumps(trace(kind, a.length, mesh, a.block, a.tile, a.micro_tokens, a.compile_tpu)),
            flush=True,
        )
