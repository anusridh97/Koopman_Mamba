# Matched 1.5B SKA training on one H200, then eight

Use this procedure for the matched 100B experiment. Optimize **sustained aggregate training tokens/s** subject to the requested numerical contract. An estimate, CPU replay or successful compilation cannot establish GPU parity or a speedup. Benchmarking ends with a recommendation unless the task also calls for training.

For the next task use **one H200**. Follow sections 1, 2, 2A and 2B. Use 2C for experiment helpers and targeted verification. The earlier sweep is complete. Sections 3–6 apply only after distributed testing is requested.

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

### 2A. Confirm the B=8 finalists and Mamba control on one H200

Read the completed [sweep](docs/benchmarks/h200-1p5b-sweep/README.md), [timings](docs/benchmarks/h200-1p5b-sweep/timings.csv), [launch analysis](docs/benchmarks/h200-1p5b-sweep/launch-analysis.md) and [environment](docs/benchmarks/h200-1p5b/environment.txt). Reuse these results. The sweep at fc91217 passed all 32 new bitwise checks. All trials fit with zero fallback. B=8/S=16 reached 17,201 TPS and reserved 118.22 GiB, versus 17,156 TPS for the single B=8/S=8 trial. This 0.26% difference requires confirmation. The Mamba control so far used B=2.

Keep the same environment and H200 for every trial. The workload is 32 sequences at T=2048, seed 42, BF16 training, FP32 SKA, deterministic mode, five warmups, 50 timed updates, four microsteps and 65,536 tokens/update. Remove the ten parallel SKA branches for the Mamba-2 + SwiGLU control while retaining width, depth and vocabulary.

```bash
[[ $GPU_COUNT == 1 ]]
CURRENT=$PWD
git rev-parse HEAD > "$LAB/start.sha"
python - "$LAB/mamba2.json" <<'PY'
from dataclasses import asdict, replace
from experimentation.run.resolve import resolve_run_spec
from pathlib import Path
import json, sys
cfg = replace(resolve_run_spec("configs/runs/peer/ska-1p5b-matched.yaml").model, ska_layer_indices=())
assert (cfg.d_model, cfg.n_layers, cfg.mlp_type, cfg.compute_precision) == (1440, 43, "swiglu", "bf16")
Path(sys.argv[1]).write_text(json.dumps(asdict(cfg), indent=2))
PY
confirm_probe() {
    local label=$1 s=$2 steps=$3 r=64 rc=0 mode=${4:-}
    local -a model=(--model-from-run configs/runs/peer/ska-1p5b-matched.yaml) prefix=() extra=()
    if (( s == 0 )); then model=(--model_config "$LAB/mamba2.json"); r=0; fi
    [[ ! -e "$LAB/$label.log" ]] || return 1
    if [[ $mode == trace ]]; then
        prefix=(nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none
                --capture-range=cudaProfilerApi --capture-range-end=stop --output="$LAB/$label")
        extra=(--nsys)
    fi
    "${prefix[@]}" python -u scripts/probe_pdbs.py "${model[@]}" --seq 2048 --pdbs 8 \
        --effective-batch 32 --deterministic --warmup 5 --steps "$steps" \
        --readout-block-size "$r" --chol-block-size "$s" "${extra[@]}" \
        2>&1 | tee "$LAB/$label.log" || rc=$?
    python - "$LAB/$label" "$s" "$steps" "$rc" <<'PY'
from pathlib import Path
from scripts.bench_one_h200 import parse_probe
import json, sys
path = Path(sys.argv[1])
s, steps, rc = map(int, sys.argv[2:])
row = parse_probe(path.with_suffix(".log").read_text(), 8, 64 if s else 0, s, steps, backbone=s == 0)
if rc and not (rc == 1 and row["status"] == "OOM"):
    raise RuntimeError(f"Probe exit {rc}")
path.with_suffix(".json").write_text(json.dumps(row))
print(row)
PY
}
# Rotate first position. Use a fresh process for each trial.
for i in 1 2 3; do
    case $i in
        1) order=(8 16 0) ;;
        2) order=(16 0 8) ;;
        3) order=(0 8 16) ;;
    esac
    for s in "${order[@]}"; do
        confirm_probe "confirm-s$s-$i" "$s" 50
    done
done
python - "$LAB" <<'PY' | tee "$LAB/confirmation-summary.txt"
from pathlib import Path
from statistics import median
import json, sys
p = Path(sys.argv[1])
groups = {}
for s in (0, 8, 16):
    rows = [json.loads((p / f"confirm-s{s}-{i}.json").read_text()) for i in (1, 2, 3)]
    if any(r["status"] != "ok" for r in rows):
        print(s, "OOM, excluded", rows)
        continue
    times = [r["seconds"] for r in rows]
    groups[s] = times
    print("Mamba" if s == 0 else f"S={s}", "seconds", times,
          "median TPS", 65536/median(times), "peak reserved GiB", max(r["reserved_GiB"] for r in rows))
    if s:
        print("fallback counts", [(r["fallback_blocks"], r["blocks"], r["fallback_calls"], r["calls"]) for r in rows])
if 8 in groups and 16 in groups:
    print("S16/S8 TPS", median(groups[8])/median(groups[16]),
          "S16 paired wins", sum(b < a for a, b in zip(groups[8], groups[16])))
if 0 in groups:
    for s in (8, 16):
        if s in groups:
            print(f"S{s} SKA extra time vs Mamba {median(groups[s])/median(groups[0])-1:.2%}")
PY
```

Report all nine trials, median TPS, memory peaks, actual parameter counts and exact fallback counts. A genuine CUDA OOM is a recorded rejection. Diagnose unexpected failures and resume missing trials with unique labels and identical settings. Require two paired wins and a median gain beyond noise. Within about 2%, favor S=8 unless S=16 has another measured advantage. Keep B=4/S=16 as a backup for distributed memory. The B=8 Mamba control measures marginal SKA cost on this backbone, not Mamba-3. Changing B/S may change floating-point rounding despite same-shape parity. Preserve the B=2/S=8 path for strict continuity.

### 2B. Profile and optimize the backward pass and elementwise operations

At B=8/S=8 the previous trace showed 97.13% busy time, 0.956 launches/token, 2.578 s backward span/update, 73,010 vectorized elementwise kernels totaling 1,156 ms and three BF16 CUTLASS variants totaling 2,256 ms over two updates. Cholesky, triangular solves and the custom kernel totaled about 133 ms. Profile the missing B=8/S=16 and Mamba B=8 cases. Reuse the old S=8 raw capture if available, otherwise recapture for the same-session comparison. Profile only viable shapes. Exclude profiles from TPS medians.

```bash
trace_finalist() {
    local s=$1 label="trace-final-s$1"
    confirm_probe "$label" "$s" 2 trace
    test -s "$LAB/$label.nsys-rep"
    for report in cuda_gpu_kern_sum cuda_api_sum nvtx_gpu_proj_sum; do
        nsys stats --report "$report" --format csv "$LAB/$label.nsys-rep" | tee "$LAB/$label-$report.csv"
    done
    python scripts/analyze_h200_launches.py "$LAB/$label.sqlite" | tee "$LAB/$label-launches.txt"
}
trace_finalist 16
trace_finalist 0
# If the previous S=8 capture is unavailable: trace_finalist 8
```

Use CUDA runtime correlation IDs across autograd worker threads to associate launches with CPU phase windows. Default NVTX GPU projections missed most backward kernels in the sweep. Use module-level annotations on a separate diagnostic run to identify which shapes and operations account for dominant GEMM and elementwise time. Report forward, backward and optimizer spans, kernel costs and exposed gaps. Avoid adding overlapping API/device durations.

**Implement and measure at least one promising backward reuse/layout experiment and one elementwise fusion experiment on this H200.** Rank by attributed kernel time at the chosen B=8/S. Keep the incumbent intact, work in separate candidate worktrees, and measure each change independently. If a direction regresses or fails parity, save its patch and logs, revert within the experiment and move to the next target.

| Candidate | What to investigate |
|---|---|
| SwiGLU gates and backward (`koopman_lm/modules/mlp/swiglu.py`) | Fuse observed pointwise SiLU/multiply work and adjoint if dominant. Preserve intermediate BF16 rounding and gradient reductions. |
| SKA adjoint (`koopman_lm/kernels/chol_block.py`, `_BlockCore.backward`, `_key_gradient`) | Reuse exact forward key/lagged layouts if rematerialization is costly. Avoid redundant padding, transpose copies and pointwise temporaries. Preserve lag routing and FP32 summation order. |
| Blocked readout / operator backward (`koopman_lm/kernels/inverse_cholesky.py`) | Measure packed-tile copies, triangular masking, saved intermediates. Cache forward values only if backward recomputes them. |
| Other dominant kernels | Follow measured attribution in RMSNorm, Mamba, LM-head loss or BF16 GEMMs. Test layout, fusion and workspace reuse while preserving the original weighted loss and precision. |

Avoid spending this round on cross-block Cholesky or full-step CUDA Graphs. The measured opportunity is small at B=8 and full-step capture faces host routing and variable repair indices. Keep every guard. Memory is tight, so evaluate extra caching with its measured peak cost.

Define the helpers in 2C. For each candidate, start at the untouched control commit (or latest verified incumbent), create a detached worktree with `git worktree add --detach "$LAB/ablation-NAME" HEAD` and save the diff. Rebuild in a fresh extension and Triton cache directory. Set S to the confirmed winner. After parity, run `STEPS=50 pair_one NAME "$CURRENT" "$LAB/ablation-NAME" 8 "$S"`. Compare both sides at the same B/S and within this session.

- For SKA changes run `python scripts/check_chol_bitwise.py --sweep` and the GPU pytest suite in 2C. For other kernels add focused tests using the same inputs, parameters and output cotangents on incumbent and candidate. Check output, input and parameter gradient bits including signed zero, shape, dtype and finiteness. Cover actual B=8/T=2048 shapes and relevant edge cases.
- For every promoted change add a reproducible full-model bitwise comparison at the same B/S. Use identical seed, initialization, synthetic batches and optimizer state. Run two complete optimizer updates with four microsteps each, clipping and fused AdamW. Compare loss bits per microstep, every accumulated gradient before clipping, gradient norm, updated parameters and optimizer moments. Compare fallback counts. Sequential processes with per-tensor SHA256 hashes of contiguous CPU bytes, shape, dtype and stable parameter names avoid holding two models in GPU memory. Check finiteness separately. Preserve the checker and logs. These checks do not establish trajectory-wide bitwise equality.
- Require three alternating 50-update pairs, at least two wins outside timing noise, matching same-input fallback rates and safe measured peak memory. A changed operation order, precision, guard or failed bitwise test cannot be counted as an exact optimization. Reprofile the winner and rerun paired timing of combined accepted changes against the original incumbent.

Write `$LAB/decision.txt` with the nine confirmation trials, B=8 Mamba comparison, chosen B/R/S, ranked kernel costs, every attempted patch, parity logs, paired medians, measured memory and next steps. Record the selected clean commit in `$LAB/candidate.sha`, keeping `start.sha` unchanged. Save verified patches if commit authorization is absent. If no experiment wins, retain the incumbent and report why. **Stop on one H200.** Do not allocate eight GPUs or start a real-data pilot or training until asked.


### 2C. Full revalidation and optional regression checks

Define the helpers below for 2B. A full rerun, if needed, is `python -u scripts/bench_one_h200.py "$LAB/one"` in a fresh LAB, followed by `python scripts/bench_one_h200.py "$LAB/one" --check`. It covers all original controls and 46 bitwise cases.

```bash
CURRENT=$PWD
V1="$LAB/one/reference"  # only needed after a full screen has prepared the pinned reference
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
    local cache_id
    cache_id=$(printf '%s' "$root" | sha256sum | cut -c1-16)
    mkdir -p "$CACHE/$cache_id/torch" "$CACHE/$cache_id/triton"
    local -a prefix=() extra=()
    [[ $GPU_COUNT == 1 && ! -e $log ]] || return 1
    if [[ ${6:-} == trace ]]; then
        prefix=(nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none
                --capture-range=cudaProfilerApi --capture-range-end=stop --output="$LAB/$label")
        extra=(--nsys)
    fi
    TORCH_EXTENSIONS_DIR="$CACHE/$cache_id/torch" TRITON_CACHE_DIR="$CACHE/$cache_id/triton" \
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
    python - "$LAB" "$tag" "$b" "$s" "$STEPS" <<'PY' | tee "$LAB/$tag-summary.txt"
from pathlib import Path
from statistics import median
from scripts.bench_one_h200 import parse_probe
import sys
lab, tag, b, s, steps = sys.argv[1:]
def row(side, i):
    log = (Path(lab) / f"{tag}-{side}-{i}.log").read_text()
    result = parse_probe(log, int(b), 64, int(s), int(steps))
    assert result["status"] == "ok", result
    print(side, i, result)
    return result
pairs = []
for i in (1, 2, 3):
    old, new = row("old", i), row("new", i)
    for key in ("params", "fallback_blocks", "blocks", "fallback_calls", "calls"):
        assert old[key] == new[key], (key, old, new)
    pairs.append((old["seconds"], new["seconds"]))
old, new = map(median, zip(*pairs))
print("s/update", pairs, "wins", sum(y < x for x, y in pairs))
print(f"Median TPS {65536/old:,.0f} -> {65536/new:,.0f}, speedup {old/new:.4f}x")
PY
}
```

For a new candidate, set `name` and the selected `S` (8 or 16), and run the following after implementing the isolated change. Use the full-model gate in 2B before timing.

```bash
name=packing
S=8
(
    cd "$LAB/ablation-$name"
    export PYTHONPATH="$PWD" TORCH_EXTENSIONS_DIR="$CACHE/$name/torch" TRITON_CACHE_DIR="$CACHE/$name/triton"
    mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"
    git diff > "$LAB/$name.patch"
    build_chol 2>&1 | tee "$LAB/$name-build.log"
    verify_one "$LAB/$name-verify"
)
# After candidate-specific and full-model parity in 2B:
STEPS=50 pair_one "$name" "$CURRENT" "$LAB/ablation-$name" 8 "$S"
```

For a verified winner rerun the gates on the final clean commit. Retain all evidence and stop on one GPU.

## 3. Validate on one node with eight H200s

Only when distributed testing is requested, start a fresh allocation and shell. Set `export GPU_COUNT=8 ONE_LAB=/absolute/path/to/the/single-GPU-LAB` and set `H200_ROOT` again. Rerun section 1 and the build block at the start of section 2. Skip 2A–2C. Compare environments and investigate version changes before timing.

```bash
[[ $GPU_COUNT == 8 && -s "$ONE_LAB/decision.txt" ]]
test -s "$ONE_LAB/confirmation-summary.txt"
# Consult 2B decision and exact final parity/paired evidence before launching.
cmp "$ONE_LAB/candidate.sha" "$LAB/candidate.sha"
cat "$ONE_LAB/decision.txt"
OUT_DIR="$LAB/verify" bash scripts/check_chol_h200.sh verify
```

Require successful `bitwise.log` and `ddp-bitwise.log` with no skipped GPU checks. Inspect `parity.log` and `ddp.log` for dense tolerance checks. Repeat the fixed controls below, then retest the single-GPU finalists with DDP. Only this stage measures communication and aggregate TPS.


Use unique result directories. Start at B=2/S=8/R=64 with T=2048 and global batch 256, giving 524,288 tokens/update and accumulation 32/B.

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
probe b8-s16 8 64 16 "${ddp[@]}"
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

On one GPU use the traces and optimization loop in 2B and the helpers in 2C. The wrapper and previous-version launch below are eight-GPU only. Profile the relevant B/S after unprofiled timing. The wrapper always enables R=64 and both DDP options. With Nsight Systems on PATH, this records two updates after warmup and creates one report per rank.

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

For regressions, isolate one historical change per detached worktree, rebuild with a fresh cache, verify, and rerun the matched probe.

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

From the selected clean checkout, override the eight-node YAML. Set `SHARD_DIR` to the matched shard with `meta.json`, `train.bin` and optional `weights.bin`. Replace B/R/S/NS/BV with the verified winner.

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
