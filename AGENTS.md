# Matched 1.5B SKA training on one H200, then eight

Use this procedure for the matched 100B experiment. Optimize **sustained aggregate training tokens/s** subject to the requested numerical contract. An estimate, CPU replay or successful compilation cannot establish GPU parity or a speedup. Benchmarking ends with a recommendation unless the task also calls for training.

For the next task use **one H200** and sections 1, 2, 2A and 2B only. Reuse the published controls and run the remaining sweeps, Mamba-only benchmark and launch analysis. Sections 2C–6 cover later work only.

## 1. Start in the repository root

Start a clean Bash shell at the checkout root. Request one visible H200 from the scheduler for the first phase. Respect its device mask. Use the existing Mamba training environment with CUDA PyTorch, matching toolkit and host compiler, Ninja, pytest and the lab dependencies in `pyproject.toml`. Set `H200_ROOT` to a writable **persistent absolute directory outside the checkout**. The synthetic benchmarks need no shard. Keep the checkout clean and leave other people's runs and changes intact.

```bash
set -euo pipefail
: "${H200_ROOT:?Set H200_ROOT to persistent storage outside the repo}"
export GPU_COUNT=${GPU_COUNT:-1}
[[ $GPU_COUNT == 1 || $GPU_COUNT == 8 ]]
[[ ${WORLD_SIZE:-1} == 1 && $H200_ROOT == /* ]]
[[ -z $(git status --porcelain) ]]
mkdir -p "$H200_ROOT"
LAB=$(mktemp -d "$H200_ROOT/matched.XXXXXXXX")
export LAB
printf 'Results in %s\n' "$LAB"
BASE=bd2f263824b7508e74242e7d31fa7e2fd2ccecb6
git status --short
git rev-parse HEAD | tee "$LAB/candidate.sha"
git cat-file -e "$BASE^{commit}" || git fetch --no-tags origin "$BASE"
export TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MAX_JOBS=2 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD"
CACHE=$(mktemp -d "${TMPDIR:-/tmp}/ska.XXXXXXXX")
export TORCH_EXTENSIONS_DIR="$CACHE/torch" TRITON_CACHE_DIR="$CACHE/triton"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"
nvidia-smi | tee "$LAB/gpus.txt"
nvidia-smi topo -m | tee "$LAB/topology.txt"
nvcc --version
ninja --version
python - <<'PY' | tee "$LAB/environment.txt"
import os, torch, mamba_ssm, causal_conv1d, pytest, transformers
from torch.utils.cpp_extension import CUDA_HOME
from pathlib import Path
print(torch.__version__, torch.version.cuda, CUDA_HOME)
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
n = int(os.environ["GPU_COUNT"])
assert torch.cuda.device_count() == n
assert all("H200" in torch.cuda.get_device_name(i) for i in range(n))
assert all(torch.cuda.get_device_capability(i) == (9, 0) for i in range(n))
assert CUDA_HOME and (Path(CUDA_HOME) / "bin/nvcc").is_file()
PY
python -m pip freeze > "$LAB/packages.txt"
```

Confirm the allocated GPUs are idle. Offline, substitute `export CHOL_BASELINE_DIR=/absolute/path/to/unpacked-bd2f263` for the Git fetch. The checker verifies three source hashes. Keep the pinned reference unchanged.

## 2. Compile and verify before timing

```bash
build_chol() {
    python -c 'from koopman_lm.kernels.chol_block import _extension; print(_extension().__file__)'
}
build_chol 2>&1 | tee "$LAB/build.log"
```

This builds `koopman_lm/kernels/csrc/chol_block.cu` once before DDP. Keep the launcher's `--no_compile --no_gradient_checkpointing`. The extension uses its own JIT. Skip the separate B200 prefix-scan build in `scripts/setup_env.sh`. For a stale build, use a fresh node-local `TORCH_EXTENSIONS_DIR`, check the compiler against `torch.version.cuda`, rebuild and rerun verification.

- On failure, save the first failing seed, shape, tensor, rank and fallback counts. Repeat with the same settings. Isolate the change before continuing. Never relax the comparisons, disable repair or change the ridge, jitter, warm prefix, precision, reduction order or determinism to claim a speedup.
- Without GPUs, run `OMP_NUM_THREADS=1 python -m pytest -q -rs code-tests/test_chol_block.py code-tests/test_chol_stats.py code-tests/test_chol_wiring.py code-tests/test_blocked_value_readout.py code-tests/test_probe_pdbs.py code-tests/test_ddp_efficiency.py code-tests/test_chol_sweep.py code-tests/test_bench_one_h200.py code-tests/test_h200_launches.py`. Report GPU checks as pending.

### 2A. Next run on one H200 only

**Use `--remaining` on this branch.** Read the [benchmark report](docs/benchmarks/h200-1p5b/README.md), [environment](docs/benchmarks/h200-1p5b/environment.txt), [parity results](docs/benchmarks/h200-1p5b/numerical-parity.md) and [profiling results](docs/benchmarks/h200-1p5b/nsight-analysis.md) from `73f99ac` first. Reuse these results. Skip all 18 old B=2 timings, the 14 completed single-GPU bitwise checks, the 95-test GPU run, the pinned/current B2/S8 captures and the completed DDP checks. Eight-GPU timing is still pending. Do not launch DDP, a real-data pilot or training for this task.

After sections 1 and 2, run the following block once from the repo root. Keep the same environment and idle node for all trials. Use a fresh LAB and the scheduler's existing device mask. No shard is required.

```bash
[[ $GPU_COUNT == 1 ]]
if command -v nsys >/dev/null; then
    nsys --version | tee "$LAB/nsys-version.txt"
else
    echo "Nsight Systems missing. Collect timings, then load it and resume."
fi
python -u scripts/bench_one_h200.py "$LAB/one" --remaining 2>&1 | tee "$LAB/one-run.log"
```

The remaining workload uses T=2048, BF16 training, FP32 SKA, seed 42 and 32 synthetic sequences per update (65,536 tokens). Each unprofiled trial uses a fresh process, five warmups and twenty timed updates. The per-rank workload equals 256/8. Keep the production settings unchanged.

| Run | Microbatch B | Accumulation | Readout R | Cholesky S |
|---|---|---|---|---|
| Mamba-2 + SwiGLU, SKA disabled, three trials | 2 | 16 | 0 | 0 |
| Current fused | 2 | 16 | 64 | 4, 16 |
| Current fused | 4 | 8 | 64 | 4, 8, 16 |
| Current fused | 8 | 4 | 64 | 4, 8, 16 |

- First check the **32 remaining cases** with `check_chol_bitwise.py --remaining`. At B=4 and 8 test FP32 seeds 17/43/72 and mixed fallback for every S. Check BF16 SKABlock outputs, gradients and routing for all eight new B/S pairs against the pinned fused kernels at the same shape. Changing shapes can change rounding.
- Measure all eight cells, including **all three B=8 cells**. Only an explicit CUDA OOM on an alternative timing row counts as an attempted rejection. The probe can return success after OOM. Record it and keep going in new processes. The runner repeats the fastest viable alternative twice more. Never select a one-off result.
- Check the printed Mamba control has 43 layers, d_model=1440, SwiGLU and `ska_layers=0`. The control removes the ten parallel SKA branches, keeping the backbone and vocabulary. Record the actual parameter counts. This measures Mamba-2 backbone throughput. It has fewer parameters than the SKA model and cannot establish Mamba-3 throughput.
- Capture **new** two-update traces for the Mamba-only control and feasible B=4/8 at S=8. If neither fits, the runner selects another viable SKA cell and the comparison must disclose its S. If none fit, report the absence of an alternative SKA trace. Never rank profiled timings.

The run stops on failed parity, bad counter denominators, absent evidence or unexpected errors. Inspect `*.partial` and the run log. For a recoverable interruption on the same commit, GPU allocation and software stack, use `python -u scripts/bench_one_h200.py "$LAB/one" --remaining --resume`. It revalidates completed logs. Missing Nsight blocks completion but preserves unprofiled timing results.

### 2B. Audit and investigate launch overhead

```bash
python scripts/bench_one_h200.py "$LAB/one" --remaining --check
cat "$LAB/one/summary.txt" "$LAB/one/timings.csv" "$LAB/one/launches.log"
for log in "$LAB"/one/trace-*-{cuda_gpu_kern_sum,cuda_api_sum,nvtx_gpu_proj_sum}.log; do
    echo "$log"
    head -40 "$log"
done
```

The existing B=2/S=8 trace recorded 499,046 kernels across 131,072 tokens (3.807 launches/token), 8,603 ms of summed kernel durations and 4,106 ms of gaps. The custom Cholesky kernel was 0.81% of summed kernel time. This excludes separate boundary construction, solves and whitening. Reuse the original SQLite export if the earlier operator retained it. For example, set `OLD_SQLITE` to the current fused two-update capture and run `python scripts/analyze_h200_launches.py "$OLD_SQLITE"`. Only the summary is checked into Git.

1. Compare launches per token, median and p95 kernel duration, launch API counts and duration, GPU busy fraction and gaps per update across the S=8 microbatches. The analyzer merges all device streams including copies and memsets. For gaps ending with a uniquely correlated kernel, check how much time elapsed before its host launch API began. Report correlation coverage. A long gap alone cannot establish CPU starvation.
2. Use NVTX GPU projections to separate forward, backward and optimizer time. Inspect the top short, frequently launched kernels, GEMMs, factorization, triangular solves, and CUDA event waits. Review the timeline for the largest exposed gaps. Separate host and device time, overlapping ranges and unclassified work. Do not add API durations to GPU durations.
3. On the no-fallback path the mask read and warm-prefix jitter check each wait for a CUDA event per SKA call. Expect 320 such waits/update at B=2, 160 at B=4 and 80 at B=8 before other waits. Check whether waits expose idle time. Keep both safeguards. Whole-step CUDA Graph capture would have to handle those host decisions and variable repair indices. If late launches dominate, investigate fixed-shape Mamba/MLP regions separately in a future experiment. If the GPU stays busy, prioritize dominant device kernels instead.
4. Check the hypothesis against **unprofiled** seconds/update. Larger B also changes matrix shapes and efficiency. A launch-count reduction alone cannot prove a speedup. Attribute gains conservatively and flag differences in environment or capture overhead.

Write `$LAB/decision.txt` and return the LAB path, commit, environment, every cell including OOMs, repetitions, median seconds/update and TPS, warmup/allocated/reserved GiB, fallback counts and rates, launch findings, log paths and recommendation. Include Mamba-only TPS and compare with the historical B=2/S=8 **20-step** median (13,069 TPS, 5.0146 s/update). Label the comparison cross-run. Keep the 50-step result (13,145 TPS) separate. Maintain B=2/R=64/S=8 for strict continuity. Mark faster shapes as candidates pending same-session confirmation and DDP testing. **Stop here for this one-GPU task.**

### 2C. Full revalidation and optional regression checks

Use this only for a changed model or kernel, incompatible reference, or explicitly requested reruns. For a fresh full screen use a new LAB, run `python -u scripts/bench_one_h200.py "$LAB/one"` and audit with `python scripts/bench_one_h200.py "$LAB/one" --check`. This includes the original controls, 46 bitwise cases, dense tolerance tests, all nine cells, the Mamba control and both pinned/current B2/S8 traces. Never use a supplemental result as a fresh control pair. For close full-screen results, use `STEPS=50 pair_one longer "$V1" "$CURRENT" 2 8` after defining these helpers. Compare at the same B/S, use unique labels, require a lower median outside timing noise and wins in at least two of three pairs. Retain the incumbent on a tie.

```bash
CURRENT=$PWD
V1="$LAB/one/reference"
verify_one() {
    local out=$1
    mkdir -p "$out"
    python scripts/check_chol_bitwise.py --sweep 2>&1 | tee "$out/bitwise.log"
    python -m pytest -q -s -rs code-tests/test_chol_block.py code-tests/test_chol_stats.py \
        code-tests/test_chol_wiring.py code-tests/test_blocked_value_readout.py \
        2>&1 | tee "$out/parity.log"
    if grep -Eq '[0-9]+ skipped|^SKIPPED' "$out/parity.log"; then
        echo 'Resolve skipped checks before timing' >&2
        return 1
    fi
}
WARMUP=5 STEPS=20
single_probe() {
    local label=$1 root=$2 b=$3 r=$4 s=$5
    local log="$LAB/$label.log"
    local -a prefix=() extra=()
    [[ $GPU_COUNT == 1 && ! -e $log ]] || return 1
    if [[ ${6:-} == trace ]]; then
        prefix=(nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none
                --capture-range=cudaProfilerApi --capture-range-end=stop --output="$LAB/$label")
        extra=(--nsys)
    fi
    "${prefix[@]}" python -u "$root/scripts/probe_pdbs.py" \
        --model-from-run configs/runs/peer/ska-1p5b-matched.yaml \
        --seq 2048 --pdbs "$b" --effective-batch 32 --deterministic \
        --warmup "$WARMUP" --steps "$STEPS" --readout-block-size "$r" \
        --chol-block-size "$s" "${extra[@]}" 2>&1 | tee "$log" || return 1
    awk -v b="$b" 'NF==9 && $1==b && $2*b==32 && $3==32 && $7 ~ /^[0-9]+[.][0-9]+$/ && $7>0 {n++}
                    END {exit n!=1}' "$log" || return 1
    if (( s > 0 )); then grep -F '[ska-chol] timed' "$log"; fi
}
pair_one() {
    local tag=$1 left=$2 right=$3 b=$4 s=$5 i
    for i in 1 2 3; do
        if (( i == 2 )); then
            single_probe "$tag-new-$i" "$right" "$b" 64 "$s"
            single_probe "$tag-old-$i" "$left" "$b" 64 "$s"
        else
            single_probe "$tag-old-$i" "$left" "$b" 64 "$s"
            single_probe "$tag-new-$i" "$right" "$b" 64 "$s"
        fi
    done
    python - "$LAB" "$tag" "$b" <<'PY' | tee "$LAB/$tag-summary.txt"
from pathlib import Path
from statistics import median
import sys
lab, tag, b = sys.argv[1:]
def seconds(side, i):
    lines = (Path(lab) / f"{tag}-{side}-{i}.log").read_text().splitlines()
    row, = [p for p in map(str.split, lines) if len(p) == 9 and p[0] == b and p[2] == "32"]
    return float(row[6])
pairs = [(seconds("old", i), seconds("new", i)) for i in (1, 2, 3)]
old, new = map(median, zip(*pairs))
print("s/update", pairs, "wins", sum(y < x for x, y in pairs))
print(f"Median TPS {65536/old:,.0f} -> {65536/new:,.0f}, speedup {old/new:.4f}x")
PY
}
```

If profiling identifies a regression, prioritize the four isolation experiments in section 4 by measured cost. For each authorized one-change experiment, prepare the detached worktree described in section 4, then run this block with a unique name matching that worktree. Keep the current driver and config fixed.

```bash
name=packing
(
    cd "$LAB/ablation-$name"
    export PYTHONPATH="$PWD" TORCH_EXTENSIONS_DIR="$CACHE/$name/torch" TRITON_CACHE_DIR="$CACHE/$name/triton"
    mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"
    git diff > "$LAB/$name.patch"
    build_chol 2>&1 | tee "$LAB/$name-build.log"
    verify_one "$LAB/$name-verify"
    pair_one "$name" "$CURRENT" "$PWD" 2 8
)
```

Rerun the full screen on the clean final commit after a kernel or model change. Save the recommendation, exact B/R/S, paired medians, memory headroom, fallback counts, rejected cases and reasons in `$LAB/decision.txt`. Include paths to the verification and timing logs. Keep the pinned control and the strongest verified candidate. If nothing improves, report that finding and retain the incumbent. Do not scale unresolved correctness failures or extrapolate eight-GPU TPS. For a single-GPU task stop here and report the absolute LAB path.

## 3. Validate on one node with eight H200s

Only when distributed testing is requested, start a fresh allocation and shell. Set `export GPU_COUNT=8 ONE_LAB=/absolute/path/to/the/single-GPU-LAB` and set `H200_ROOT` again. Rerun section 1 and the build block at the start of section 2. Skip 2A–2C. Compare environments and investigate version changes before timing.

```bash
[[ $GPU_COUNT == 8 && -s "$ONE_LAB/decision.txt" ]]
audit=()
if [[ $(cat "$ONE_LAB/one/scope") == remaining ]]; then audit=(--remaining); fi
python scripts/bench_one_h200.py "$ONE_LAB/one" --check "${audit[@]}"
cmp "$ONE_LAB/candidate.sha" "$LAB/candidate.sha"
cat "$ONE_LAB/decision.txt"
OUT_DIR="$LAB/verify" bash scripts/check_chol_h200.sh verify
```

Require successful `bitwise.log` and `ddp-bitwise.log` with no skipped GPU checks. Inspect `parity.log` and `ddp.log` for dense tolerance checks. Repeat the fixed controls below, then retest the single-GPU finalists with DDP. Only this stage measures communication and aggregate TPS.


Use separate result directories. The scripts overwrite files within a directory. Start at microbatch B=2, Cholesky block S=8, readout R=64. Hold T=2048, global batch 256 and the optimizer settings fixed. Each update processes 524,288 tokens. Accumulation is 32/B on eight ranks.

```bash
export PDBS=2 CHOL_BLOCK=8 WARMUP=5 STEPS=20
OUT_DIR="$LAB/stages" bash scripts/check_chol_h200.sh bench
for i in 1 2 3; do
    OUT_DIR="$LAB/pair-$i" bash scripts/check_chol_h200.sh compare
done
cat "$LAB/stages/summary.txt" "$LAB"/pair-*/summary.txt
grep -F '[ska-chol]' "$LAB"/pair-*/{baseline,fused}.log
python - "$LAB" <<'PY' | tee "$LAB/medians.txt"
from pathlib import Path
from statistics import median
import sys
pairs = []
for i in (1, 2, 3):
    lines = (Path(sys.argv[1]) / f"pair-{i}/summary.txt").read_text().splitlines()
    times = {p[0]: float(p[1]) for p in map(str.split, lines) if p and p[0] in ("baseline", "fused")}
    pairs.append((times["baseline"], times["fused"]))
old, new = map(median, zip(*pairs))
print("s/update pairs", pairs, "wins", sum(b < a for a, b in pairs))
print(f"Median TPS {524288/old:,.0f} -> {524288/new:,.0f}, speedup {old/new:.4f}x")
PY
```

| Row | Readout R | Cholesky S | DDP no_sync and bucket views |
|---|---:|---:|---|
| `original` | 0 | 0 | off |
| `readout` | 64 | 0 | off |
| `ddp_readout` | 64 | 0 | on |
| `baseline` in compare | 64 | 8 | on, previous fused kernels |
| `fused` | 64 | 8 | on, current kernels |

`bench` uses original **settings** in the current harness. `compare` isolates the last four optimizations together. `all` only runs verification and the stage benchmark. Use the slowest rank's seconds/update, aggregate TPS, peak allocated and reserved GiB, and both fallback rates. Investigate different fallback counts on identical inputs. Require a lower median and wins in at least two of three pairs. Treat a difference within run-to-run variation as unresolved. Repeat close pairs with `STEPS=50`, alternating which checkout runs first using the individual probe below. Keep the verified incumbent on a tie.

### Screen candidates one at a time

Run each probe in its own eight-rank process group. Use unique labels. The larger microbatch can fit the fused path even when the dense control runs out of memory.

```bash
probe() {
    local label=$1 b=$2 r=$3 s=$4
    shift 4
    python -m torch.distributed.run --standalone --nproc_per_node=8 \
        scripts/probe_pdbs.py --model-from-run configs/runs/peer/ska-1p5b-matched.yaml \
        --seq 2048 --pdbs "$b" --effective-batch 256 --deterministic \
        --warmup "$WARMUP" --steps "$STEPS" --readout-block-size "$r" \
        --chol-block-size "$s" "$@" 2>&1 | tee "$LAB/$label.log"
}
ddp=(--no-sync --gradient-as-bucket-view)
probe b2-s8-nosync 2 64 8 --no-sync
probe b2-s8-views 2 64 8 --gradient-as-bucket-view
probe b2-s8-neither 2 64 8
# For fresh runs, execute only the lines matching the shortlist from 2B.
probe b2-s4 2 64 4 "${ddp[@]}"
probe b2-s16 2 64 16 "${ddp[@]}"
probe b4-s8 4 64 8 "${ddp[@]}"
probe b8-s8 8 64 8 "${ddp[@]}"
```

For a fresh run, retest shortlisted B=4 or B=8 variants with e.g. `probe b4-s16 4 64 16 "${ddp[@]}"`. Retest the finalists at least three times and compare with the same B and DDP options when attributing gains. On OOM, let torchrun terminate its workers and retry the smaller batch in a new process group. Never change the effective batch to fit.

**Numerical scope matters.** Changing B, S, R or DDP reduction timing can change rounding. For strict continuity with the previous fused run, keep B=2, S=8, R=64 and both DDP options. Other settings are fresh-run experiments. Together, the prior run and supplemental checks cover all nine shapes. The standard DDP check stays at B=2/S=8. For a different fused finalist at R=64, run the additional checks below. They compare old and new at the **same** settings. They do not prove equality across shapes.

```bash
# Example finalist. NS enables no_sync and BV enables bucket views.
B=4 S=8 NS=1 BV=1
[[ $B =~ ^(2|4|8)$ && $S =~ ^(4|8|16)$ && $NS =~ ^[01]$ && $BV =~ ^[01]$ ]]
shape=$(mktemp -d "$LAB/shape.XXXXXXXX")
git worktree add --detach "$shape" HEAD
(
    cd "$shape"
    export PYTHONPATH="$PWD"
    sed -i -e "s/torch.randn(2, /torch.randn($B, /g" \
           -e "s/ska_chol_block_size=8/ska_chol_block_size=$S/g" \
           scripts/check_chol_ddp.py
    sed -i -e "s/model.no_sync() if i == 0/model.no_sync() if $NS and i == 0/" \
           -e "s/gradient_as_bucket_view=True) for m/gradient_as_bucket_view=bool($BV)) for m/" \
           scripts/check_chol_ddp.py
    git --no-pager diff -- scripts/check_chol_ddp.py
    python -m torch.distributed.run --standalone --nproc_per_node=8 \
        scripts/check_chol_ddp.py --bitwise 2>&1 | tee "$shape/shape-ddp.log"
)
```

Check the diff and printed shapes. Only the test inputs, block size, DDP settings and labels should change. Keep this worktree for diagnostics only. The DDP checker exercises two microsteps. The throughput probe uses the full accumulation count.

## 4. If gains disappear

On one GPU use the required traces from 2A and the ablation commands in 2C. The wrapper and previous-version launch below are eight-GPU only. Profile the relevant B/S after unprofiled timing. The wrapper always enables R=64 and both DDP options. With Nsight Systems on PATH, this records two updates after warmup and creates one report per rank.

```bash
OUT_DIR="$LAB/trace" PDBS=2 CHOL_BLOCK=8 STEPS=2 bash scripts/check_chol_h200.sh profile
nsys stats --report cuda_gpu_kern_sum --report cuda_api_sum "$LAB/trace/fused-rank0.nsys-rep"
```

Inspect all eight timelines for the slow rank. Profiling overhead makes these traces unsuitable for ranking TPS.

| Observation | Next action |
|---|---|
| Readout alone loses | Compare `probe dense-ddp 2 0 0 "${ddp[@]}"` with `ddp_readout`. Check copies, layouts and peak memory. A component can still help the combined path. |
| DDP gains vanish | Compare the three DDP flag combinations with `fused`. Check exposed NCCL time and whether only the last microstep synchronizes with no_sync. |
| Fused loses to `ddp_readout` | Inspect `[ska-chol]` block and layer-call rates. Compare S=4/8/16, warm prefix costs, repair work and event waits. S=0 selects dense Cholesky. |
| Current fused loses to `baseline` | Recheck on the same node in reverse order. Use the previous fused checkout below if it wins. Keep the current branch intact. |
| Synthetic TPS rises but shard TPS falls | Check dataloader stalls, storage, CPU allocation, checkpoint pauses and fallback on real examples. Prefer the stable real-data result. |

For the four latest changes there are no independent CLI switches. If investigating a regression, create a separate detached worktree per change with `git worktree add --detach "$LAB/ablation-NAME" HEAD`. Change one thing at a time under `koopman_lm/kernels/`, rebuild in a fresh extension directory, verify, and rerun the same probe. Use the profiler to prioritize.

- **Host waits** — defer the mask transfer until after the compact call and use the original jitter check in the warm and repair paths. Preserve both guards and counters.
- **Coefficient cache** — set `cache_coefficients=False` at the `cuda_chol_core` call to `_hybrid`. Check memory and backward time.
- **Readout packing** — restore only `blocked_value_readout` from the pinned version. Check forward and backward copies.
- **Shared memory** — in `csrc/chol_block.cu` restore the original global P/W loads and stride 32, remove the cooperative copy and barrier, and retain the cache interface. Check occupancy and spills.

Keep a change only if the combined result also wins. Reverify the exact final commit. Never train from an uncommitted ablation. To select the previous fused version, run this optional block **only if it won**. Its wrapper has `verify` and `bench` but no `compare` or `profile`.

```bash
git worktree add --detach "$LAB/v1" "$BASE"
cd "$LAB/v1"
export PYTHONPATH="$PWD" TORCH_EXTENSIONS_DIR="$CACHE/v1"
mkdir -p "$TORCH_EXTENSIONS_DIR"
build_chol
OUT_DIR="$LAB/v1-verify" bash scripts/check_chol_h200.sh verify
probe v1-confirm 2 64 8 "${ddp[@]}"
```

## 5. Prepare the measured winner for one node

Run from the selected clean checkout. Use a fresh directory for each candidate. The checked-in YAML inherits **eight nodes** and a site-specific shard. Generate an external override. Set `SHARD_DIR` to the real tokenized FineWeb shard with `meta.json`, `train.bin` and optional `weights.bin`. The tokenizer must be available in the training environment. The following values are the initial fused candidate. Replace them with the verified winner from the table and probes. NS controls no_sync and BV controls bucket views.

```bash
export B=2 R=64 S=8 NS=1 BV=1
: "${SHARD_DIR:?Set SHARD_DIR to the matched 100B shard}"
export SHARD_DIR
test -z "$(git status --porcelain)"
JOB=$(mktemp -d "$LAB/job.XXXXXXXX")
export JOB
echo "Keep JOB=$JOB for resume"
pwd > "$JOB/checkout"
git rev-parse HEAD > "$JOB/commit"
if (( S > 0 )); then build_chol; fi
python - <<'PY' | tee "$JOB/plan.txt"
import json, os, shlex, yaml
from pathlib import Path
from transformers import AutoTokenizer
from experimentation.run.data_verify import verify_data
from experimentation.run.launchers import LocalLauncher
from experimentation.run.resolve import resolve_run_spec
from experimentation.run.spec import run_dir_path

root = Path(os.environ["JOB"])
shard = Path(os.environ["SHARD_DIR"]).resolve()
b, r, s, ns, bv = (int(os.environ[k]) for k in ("B","R","S","NS","BV"))
assert b > 0 and 32 % b == 0 and ns in (0, 1) and bv in (0, 1)
spec = root / "run.yaml"
spec.write_text(yaml.safe_dump({
    "extends": str(Path("configs/runs/peer/ska-1p5b-matched.yaml").resolve()),
    "name": f"matched-h200-b{b}-r{r}-s{s}-ns{ns}-bv{bv}",
    "data": {"shard_dir": str(shard)},
    "model": {"ska_readout_block_size": r, "ska_chol_block_size": s},
    "runtime": {"nodes": 1, "gpus": 8, "ddp": True, "per_device_batch_size": b,
                "ddp_no_sync": bool(ns), "ddp_gradient_as_bucket_view": bool(bv)}
}))
cfg = resolve_run_spec(spec)
verify_data(cfg.data)
meta = json.loads((shard / "meta.json").read_text())
assert meta["dtype"] == "uint32" and (shard / "train.bin").stat().st_size == 4 * cfg.data.n_tokens
weights = shard / "weights.bin"
assert not weights.exists() or weights.stat().st_size == cfg.data.n_tokens
assert len(AutoTokenizer.from_pretrained(cfg.data.tokenizer)) == cfg.model.vocab_size == 128256
assert (cfg.optim.max_steps, cfg.optim.effective_batch, cfg.model.max_seq_len) == (190734, 256, 2048)
out = run_dir_path(root / "train", cfg)
(root / "run-dir").write_text(str(out))
print(shlex.join(LocalLauncher().build_command(cfg, out)))
(root / "pilot.yaml").write_text(yaml.safe_dump({
    "extends": "run.yaml", "name": cfg.name + "-pilot", "optim": {"max_steps": 60}
}))
PY
python -m experimentation.run "$JOB/run.yaml" --launcher local --run_root "$JOB/dry" --dry_run
```

Check `plan.txt` and the materialized model config for eight ranks, the actual B/R/S and DDP choices, accumulation 16 for B=2, 8 for B=4 or 4 for B=8, BF16 training, FP32 SKA, rank 32, K=1, ridge 0.008 and seed 42. Dry runs write files, so keep their root separate. The local launcher starts torchrun itself. Invoke it once from the allocated node.

## 6. Run only the requested training phase

First confirm real shard throughput in a separate pilot when training is in scope. Check disk space for optimizer state, rolling checkpoints and final weights. The pilot stays within warmup and saves every 20 steps. Compare repeatable windows between saves. Require finite loss, working checkpoints, reasonable memory headroom and stable fallback counters. Do not resume the pilot into the full schedule.

```bash
python -m experimentation.run "$JOB/pilot.yaml" --launcher local --run_root "$JOB/pilot" \
    2>&1 | tee "$JOB/pilot.log"
```

For a fresh 100B run, use the same selected build and spec. The exclusive directory creation prevents accidentally auto-resuming an earlier run.

```bash
mkdir "$JOB/train"
python -m experimentation.run "$JOB/run.yaml" --launcher local --run_root "$JOB/train" \
    2>&1 | tee "$JOB/train.log"
test -s "$(cat "$JOB/run-dir")/final/model.pt"
```

After an interruption, restore the original `JOB` path and environment, then use the following **instead of** the fresh launch. Confirm no worker is still writing, the shard and spec are unchanged, and the step in `resume.pt` has its matching `step_N/model.pt`. Keep the same eight ranks. Never migrate a 64-rank checkpoint into this run or use `--force` to resolve a collision.

```bash
cd "$(cat "$JOB/checkout")"
export PYTHONPATH="$PWD"
test "$(git rev-parse HEAD)" = "$(cat "$JOB/commit")"
run_dir=$(cat "$JOB/run-dir")
test -s "$run_dir/resume.pt"
test ! -e "$run_dir/final"
python -m experimentation.run "$JOB/run.yaml" --launcher local --run_root "$JOB/train" --resume \
    2>&1 | tee -a "$JOB/train.log"
```

Confirm the resumed step and sample count advance. Production saves every 2,000 updates. Completion means 190,734 updates (99,999,547,392 global tokens) and `final/model.pt`. The training log reports cumulative **per-rank** TPS since launch. Multiply by eight for approximate aggregate throughput. The probe already prints aggregate TPS. Report commit, exact settings, parity results, repeated timings, peak memory, fallback counts, pilot observations and log paths. Estimate remaining days as `remaining_updates × 524288 / sustained_global_TPS / 86400`.
