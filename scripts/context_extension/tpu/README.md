# TPU continuation with JAX

This is a single-host port for the three specific matched 1.5B checkpoints. It has a native JAX forward, backward, optimizer and evaluation path. No CUDA extension is invoked by training. The CPU tests exercise numerical oracles and synthetic small runs. A successful trace does not establish that a TPU can compile or fit the full graph. No physical TPU throughput or full-checkpoint parity result is claimed.

## Bring the weights across

Use Python 3.11 or newer. On an allocated TPU VM install a compatible [JAX TPU wheel and runtime](https://docs.jax.dev/en/latest/installation.html#google-cloud-tpu). The following commands assume a dedicated environment. Use a trusted local filesystem or a persistent POSIX mount for inputs, cache and checkpoints. Directory publication requires atomic rename. Run from the repository root.

```bash
python -m pip install -U 'jax[tpu]' numpy tokenizers
python -c 'import jax; print(jax.__version__, jax.local_devices()); assert jax.default_backend() == "tpu"'
```

For conversion also install PyTorch and PyYAML. A CPU build of PyTorch suffices. A separate CPU export host needs NumPy, JAX, PyTorch and PyYAML. The CPU development environment used JAX 0.7.2 and PyTorch 2.8.0. Record exact package versions and TPU device kind before comparing measurements.

1. Copy [tpu.example.json](../tpu.example.json) to `/scratch/context.json` and fill in the paths. Use [tpu-full.example.json](../tpu-full.example.json) only for an approved larger cap. Use 1, 2, 4 or 8 **local JAX devices**. Keep `parallel_evals` at 1. Run a single driver process. Multi-host slices are unsupported.
2. Point `original_bases` at three trusted PyTorch directories and `bases` at three new, distinct paths for the JAX exports. The first launch performs missing conversions automatically. Existing converted bases use the digest-checked manifest. Omit `original_bases` if exports were staged separately. Reserve roughly 18 GB for the three FP32 base exports, plus source files, scratch space and study checkpoints.
3. Follow the [data instructions](../RUN.md). Use the same pack and tokenizer on CUDA and TPU. Keep the two output roots separate. Preview on CPU without `--execute`. After compute approval use the short device check, then launch the bounded experiment.

```bash
python scripts/context_extension/run.py --config /scratch/context.json
python scripts/context_extension/run.py --config /scratch/context.json --check-only --execute
python scripts/context_extension/run.py --config /scratch/context.json --execute
```

To convert a base on a separate CPU host, repeat this command with the appropriate kind and directory. The three kinds are `ska`, `mimo` and `siso`. Copy each entire export to the corresponding configured path.

```bash
JAX_PLATFORMS=cpu python scripts/context_extension/tpu/export.py \
  --kind ska --base /scratch/f02e4a8f/final --out /scratch/jax-weights/ska
```

The exporter verifies model configuration, known weight SHA-256, parameter names, shapes, counts and tied output weights. It strips compiled-module wrappers, validates fixed SKA buffers and stacks like layers. Dense matrices retain PyTorch [out, in] order. Tied heads use the embedding once. Arrays are written as FP32 NPY files with individual SHA-256 digests and a JSON manifest. Keep these files private. Only use trusted originals and exports. A continuation directory named `step-0064.pt` on TPU contains the model and both Adam moments. It is a directory, and cannot be loaded by torch.load. Start from the original base when changing backends.

## Compare CUDA and TPU before using a new port

When both hosts are available, run `--check-only --execute` on each with the same checkout, input pack and tokenizer. Keep the original validation shard on both. If using only dev JSONL, use the same four rows on both hosts so the small check manifests agree. Copy both check results to one location. The CPU comparison accepts the two roots in CUDA, TPU order.

```bash
python scripts/context_extension/parity.py \
  /scratch/context-study/cuda-pilot-01.check-only \
  /scratch/context-study/tpu-pilot-01.check-only
```

The checker requires matching code, data, tokenizer, model identities and the actual 2K development example. It compares native CUDA and JAX on the final vocabulary logits (relative L2 below 2%), NLL (absolute change below 0.005 nats), global gradient norm (relative change below 5%) and eight validation windows (PPL within 1%). It also shows the 2K and 8K probe differences. The gradient norm alone cannot validate every gradient element. The numerical unit tests independently compare component adjoints to small PyTorch references. Cross-host parity is an additional check outside the single-host driver. Without CUDA results, label parity unverified. A full launch always checks 9,276 validation windows against each archived base before training.

## Implementation and tuning

- [engine.py](engine.py) partitions large FP32 weights and moments along a divisible dimension and keeps small vectors replicated. A single gather per sharded tensor precedes local accumulation. A reduce-scatter per sharded gradient follows the last microbatch. Norm clipping includes each replicated gradient once. The step donates old model and optimizer buffers. Full gathered weights and a local accumulated gradient still occupy device memory. See [JAX manual collectives](https://docs.jax.dev/en/latest/notebooks/shard_map.html).
- [ska.py](ska.py) scans layers and temporal tiles. It forms the exclusive-prefix inverse using a boundary factor and a causal Woodbury correction. The backward rule differentiates the SPD solves implicitly. It refines the first tile, keeps the Gram, lag moment, value statistic and last key across boundaries, and uses high-precision products for the solves. The Mamba-2 path uses a four-tap causal convolution and blockwise SSD. This solver has a different numerical path from the CUDA inverse-Cholesky implementation. Treat nonfinite values or validation drift as failures.
- [mamba3.py](mamba3.py) carries FP32 phase and state, uses distinct SISO and rank-four MIMO rotary layouts and preserves the trapezoid contribution crossing each tile boundary. Rank expansion is local to a tile. For long training sequences, nested rematerialization bounds saved states and grouped layer replay reduces residual storage. Recompute costs extra FLOPs.
- The [worker](runner.py) uses BF16 dense inputs with FP32 accumulation, FP32 master weights, a tiled vocabulary loss and whole-document data parallelism. It duplicates complete examples only to fill a final incomplete device batch and drops the copies before scoring. It never pads the time axis. The driver defaults to a private compilation cache. Use a fast private `JAX_COMPILATION_CACHE_DIR` to share compiled shapes between runs of trusted code on one host.

Start with `block=128`, `tile=512`, `micro_tokens=8192`. The block width corresponds to 128 SKA/SISO steps or 32 rank-four MIMO steps. Compare 64, 128 and 256 for the relevant [TPU generation](https://docs.cloud.google.com/tpu/docs/performance-guide). The loss tile is the number of token rows projected at once. Reduce it to 256 or 128 if the vocabulary projection dominates memory. The microbatch is at least one complete sequence. Reducing the token target can help 2K resets or replay, but it cannot shorten an individual 64K example. Keep comparison settings fixed within a study.

Use CPU tracing to inspect shapes and collectives. Use `--compile-tpu` on an approved TPU host to request XLA compilation and available memory estimates without loading or updating weights. A compiler estimate excludes other resident buffers and runtime overhead.

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 \
  python scripts/context_extension/tpu/trace.py --length 65536
python scripts/context_extension/tpu/trace.py --compile-tpu --kind mimo \
  --length 8192 --block 128 --tile 512 --micro-tokens 8192
```

Benchmark actual warm steps at each length before extrapolating cost. Compare the median `tps` excluding `first_shape` and report end-to-end time separately. The worker records available memory counters, pre-clip norm, NLL and step duration. Include first compilation, validation, diagnostics and saves in any budget estimate. Never infer a TPU speedup from the CPU graph.

## CPU regression tests

Install pytest and the repository's Python dependencies for the reference kernels. Two virtual devices exercise collectives and the checkpoint-resume test. This command uses no model files or TPUs.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu \
  XLA_FLAGS=--xla_force_host_platform_device_count=2 \
  python -m pytest -q scripts/context_extension
```
