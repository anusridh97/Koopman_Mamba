"""Lower a training step or evaluation batch to StableHLO without loading weights."""

import argparse
from functools import partial
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from plan import BATCH
import engine
import runner
from checkpoints import layout, packed_layout


TASKS = ("train", "nll", "retrieval", "validate")
RESETS = ("none", "ska", "mamba", "both", "last2")


def trace(
    kind,
    length,
    mesh,
    block=128,
    tile=512,
    micro_tokens=8192,
    compile_tpu=False,
    *,
    task="train",
    reset="none",
):
    if compile_tpu and any(d.platform != "tpu" for d in mesh.devices.flat):
        raise RuntimeError("--compile-tpu needs an actual TPU host")
    if task not in TASKS or reset not in RESETS:
        raise ValueError("invalid tracing task or reset")
    if reset != "none" and (kind != "ska" or task not in ("nll", "retrieval") or length <= 2048):
        raise ValueError("resets require SKA probes with a nonempty prefix above 2K")
    lower = 1024 if task == "nll" else 2048
    upper = 65536 if task == "train" else 262144
    if length < lower or length > upper or length & (length - 1):
        raise ValueError(f"choose a power-of-two length from {lower} through {upper}")
    shapes, stack = layout(kind)
    dims = packed_layout(shapes, stack)

    def tensor(shape, spec, dtype=jnp.float32):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, spec))

    if task == "train":
        if BATCH % (mesh.size * max(micro_tokens, length)):
            raise ValueError("choose a local device count dividing the global batch")
        specs = engine.partition(dims, mesh)
        weights = {k: tensor(shape, specs[k]) for k, shape in dims.items()}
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
        details = dict(micro_tokens=micro_tokens)
    else:
        # Match inference_model() and map_batches() without allocating the model.
        # Each chip holds one copy of the weights and receives complete sequences.
        weights = {k: tensor(shape, P()) for k, shape in dims.items()}
        batch = 2 if task == "validate" else 1
        examples = batch * mesh.size
        width = {"nll": 256, "retrieval": 8, "validate": length}[task]
        x = tensor((examples, length), P("dp"), jnp.int32)
        y = tensor((examples, width), P("dp"), jnp.int32)
        args = SimpleNamespace(kind=kind, block=block, tile=tile, reset=reset)
        fn = runner.last_fn(args, mesh) if task == "retrieval" else runner.nll_fn(args, mesh, reset)
        lowered = fn.lower(weights, x, y)
        details = dict(
            reset=reset,
            batch_per_device=batch,
            replicated_weights=True,
            input_shape=list(x.shape),
            target_shape=list(y.shape),
            output_shape=list(lowered.out_info.shape),
        )
    hlo = lowered.as_text()
    record = dict(
        kind=kind,
        length=length,
        devices=mesh.size,
        block=block,
        tile=tile,
        task=task,
        **details,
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
    p.add_argument("--task", choices=TASKS, default="train")
    p.add_argument("--reset", choices=RESETS, default="none")
    p.add_argument("--length", type=int, help="Defaults to 2048 for validation and 8192 otherwise")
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
    if a.length is None:
        a.length = 2048 if a.task == "validate" else 8192
    if a.reset != "none" and a.kind != "ska":
        p.error("--reset requires --kind ska")
    devices = jax.local_devices()
    if a.devices and a.devices > len(devices):
        p.error("requested devices unavailable")
    mesh = engine.device_mesh(devices[: a.devices])
    for kind in [a.kind] if a.kind else ["ska", "mimo", "siso"]:
        print(
            json.dumps(
                trace(
                    kind,
                    a.length,
                    mesh,
                    a.block,
                    a.tile,
                    a.micro_tokens,
                    a.compile_tpu,
                    task=a.task,
                    reset=a.reset,
                )
            ),
            flush=True,
        )
