# Matched 1.5B SKA training on one H200, then eight

Use this procedure for the matched 100B experiment. Optimize **sustained aggregate training tokens/s** subject to the requested numerical contract. An estimate, CPU replay or successful compilation cannot establish GPU parity or a speedup. Benchmarking ends with a recommendation unless the task also calls for training.

Start with one H200 in sections 1–2. Reserve one eight-GPU node for section 3 after the single-GPU checks. Use section 4 for regression analysis and sections 5–6 only for authorized real-data runs.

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
- Without GPUs, run `OMP_NUM_THREADS=1 python -m pytest -q -rs code-tests/test_chol_block.py code-tests/test_chol_stats.py code-tests/test_chol_wiring.py code-tests/test_blocked_value_readout.py code-tests/test_probe_pdbs.py code-tests/test_ddp_efficiency.py`. Report GPU checks as pending.

### 2A. One H200 only • verify the pinned comparison

Use plain Python. The `check_chol_h200.sh` wrapper requires eight visible GPUs in every mode. Leave `torchrun`, `--no-sync` and `--gradient-as-bucket-view` for section 3.

```bash
[[ $GPU_COUNT == 1 ]]
verify_one() {
    local out=$1
    mkdir -p "$out"
    python scripts/check_chol_bitwise.py 2>&1 | tee "$out/bitwise.log"
    python -m pytest -q -s -rs code-tests/test_chol_block.py code-tests/test_chol_stats.py \
        code-tests/test_chol_wiring.py code-tests/test_blocked_value_readout.py \
        2>&1 | tee "$out/parity.log"
    if grep -Eq '[0-9]+ skipped|^SKIPPED' "$out/parity.log"; then
        echo 'Resolve skipped checks before timing' >&2
        return 1
    fi
}
verify_one "$LAB/verify"
```

Check the jitter retry, FP32 seeds 17/43/72 at S=4/8/16, mixed fallback at T=139 and BF16 SKABlock at B=2/T=2048/S=8. Require bitwise agreement of the tested outputs, gradients and fallback counts with the pinned fused kernels. Dense comparisons use tolerances. This does not establish bitwise equality of full training trajectories.

### 2B. Time one rank's workload

Use 32 sequences per synthetic update (256/8), T=2048, giving 65,536 tokens and 16 microsteps at B=2 or 8 at B=4. This matches the per-rank work without communication. Keep the production recipe unchanged. Build the same three-file reference used by `compare` with the current driver.

```bash
CURRENT=$PWD
V1="$LAB/reference"
python - "$V1" <<'PY'
from pathlib import Path
import shutil, sys
from scripts.check_chol_bitwise import copy_baseline
base = Path(sys.argv[1])
shutil.copytree("koopman_lm", base / "koopman_lm", ignore=shutil.ignore_patterns("__pycache__"))
copy_baseline(base / "koopman_lm/kernels")
(base / "scripts").mkdir()
shutil.copyfile("scripts/probe_pdbs.py", base / "scripts/probe_pdbs.py")
PY
(cd "$V1" && build_chol) 2>&1 | tee "$LAB/reference-build.log"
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
single_probe original "$CURRENT" 2 0 0
single_probe readout "$CURRENT" 2 64 0
```

Run commands in a persistent Bash session. A single-GPU OOM can print `OOM` and exit zero, so the row check stops the block. Inspect the log. For a confirmed OOM record the rejected shape and continue in a fresh process with the next feasible case. If the shell exited, restore its variables and function definitions using the same LAB and cache paths. Keep missing rows, nonfinite values, missing fused counters and runtime errors out of the ranking. Diagnose unexpected failures before proceeding.

```bash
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
pair_one b2-s8 "$V1" "$CURRENT" 2 8
```

Require lower median seconds/update, at least two paired wins and a gain larger than run-to-run noise. If close, repeat with `STEPS=50 pair_one longer "$V1" "$CURRENT" 2 8`. Retain the incumbent on a tie. Record allocated, reserved and warmup peak GiB and both fallback rates. Investigate any counter difference for identical inputs. Repeat dense and readout controls three times with unique labels before attributing gains to them.

### 2C. Optimize and decide whether to scale

For strict continuity keep B=2/R=64/S=8. For a fresh-run shape search, use the shape check in section 3 on one GPU first for each new B/S. Then run these lines individually, skipping larger B if memory is tight. Compare each candidate to its same-shape pinned control with `pair_one`, for example `pair_one b4-s8 "$V1" "$CURRENT" 4 8`.

```bash
single_probe screen-b2-s4 "$CURRENT" 2 64 4
single_probe screen-b2-s16 "$CURRENT" 2 64 16
single_probe screen-b4-s8 "$CURRENT" 4 64 8
single_probe screen-b4-s4 "$CURRENT" 4 64 4
single_probe screen-b4-s16 "$CURRENT" 4 64 16
```

For a regression or unclear bottleneck, capture both sides at the same shape after timing. Exclude these runs from TPS. Compare CPU waits, kernel durations, copies, launch gaps and repair activity in the timelines. Use section 4's four isolation experiments in descending order of measured cost.

```bash
STEPS=2 single_probe trace-v1 "$V1" 2 64 8 trace
STEPS=2 single_probe trace-current "$CURRENT" 2 64 8 trace
for side in v1 current; do
    nsys stats --report cuda_gpu_kern_sum --report cuda_api_sum "$LAB/trace-$side.nsys-rep"
done
```

For each authorized one-change experiment, prepare the detached worktree described in section 4, then run this block with a unique name matching that worktree. Keep the current driver and config fixed.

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

Rerun sections 1–2 on the clean final commit after any code change. Save the recommendation, exact B/R/S, paired medians, memory headroom, fallback counts, rejected cases and reasons in `$LAB/decision.txt`. Include paths to the verification and timing logs. Keep the pinned control and the strongest verified candidate. If nothing improves, report that finding and retain the incumbent. Do not scale unresolved correctness failures or extrapolate eight-GPU TPS. For a single-GPU task stop here and report the absolute LAB path.

## 3. Validate on one node with eight H200s

Only when distributed testing is requested, start a fresh allocation and shell. Set `export GPU_COUNT=8 ONE_LAB=/absolute/path/to/the/single-GPU-LAB` and set `H200_ROOT` again. Rerun section 1 and the build block at the start of section 2. Skip 2A–2C. Compare environments and investigate version changes before timing.

```bash
[[ $GPU_COUNT == 8 && -s "$ONE_LAB/decision.txt" ]]
[[ -s "$ONE_LAB/verify/bitwise.log" && -s "$ONE_LAB/verify/parity.log" && -s "$ONE_LAB/b2-s8-summary.txt" ]]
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

For the single-GPU shape check in 2C, skip to the block beginning with `# Example finalist`. Run that block only, then return to 2C.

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
# For fresh runs, execute only the lines matching the shortlist from 2C.
probe b2-s4 2 64 4 "${ddp[@]}"
probe b2-s16 2 64 16 "${ddp[@]}"
probe b4-s8 4 64 8 "${ddp[@]}"
```

For a fresh run, retest shortlisted B=4 variants with e.g. `probe b4-s16 4 64 16 "${ddp[@]}"`. Retest the finalists at least three times and compare with the same B and DDP options when attributing gains. On OOM, let torchrun terminate its workers and retry the smaller batch in a new process group. Never change the effective batch to fit.

**Numerical scope matters.** Changing B, S, R or DDP reduction timing can change rounding. For strict continuity with the previous fused run, keep B=2, S=8, R=64 and both DDP options. Other settings are fresh-run experiments. The standard BF16 and DDP checks stay at B=2/S=8 even when the probe variables change. For a different fused finalist at R=64, run the additional checks below. They compare old and new at the **same** settings. They do not prove equality across shapes.

```bash
# Example finalist. NS enables no_sync and BV enables bucket views.
B=4 S=8 NS=1 BV=1
[[ $B =~ ^(2|4)$ && $S =~ ^(4|8|16)$ && $NS =~ ^[01]$ && $BV =~ ^[01]$ ]]
shape=$(mktemp -d "$LAB/shape.XXXXXXXX")
git worktree add --detach "$shape" HEAD
(
    cd "$shape"
    export PYTHONPATH="$PWD"
    sed -i -e "s/torch.randn(2, /torch.randn($B, /g" \
           -e "s/ska_chol_block_size=8/ska_chol_block_size=$S/g" \
           -e "s/B2 T/B$B T/g" -e "s/T2048 S8/T2048 S$S/g" \
           scripts/check_chol_bitwise.py scripts/check_chol_ddp.py
    sed -i -e "s/model.no_sync() if i == 0/model.no_sync() if $NS and i == 0/" \
           -e "s/gradient_as_bucket_view=True) for m/gradient_as_bucket_view=bool($BV)) for m/" \
           scripts/check_chol_ddp.py
    git --no-pager diff -- scripts/check_chol_bitwise.py scripts/check_chol_ddp.py
    python scripts/check_chol_bitwise.py 2>&1 | tee "$shape/shape.log"
    if (( GPU_COUNT == 8 )); then
        python -m torch.distributed.run --standalone --nproc_per_node=8 \
            scripts/check_chol_ddp.py --bitwise 2>&1 | tee "$shape/shape-ddp.log"
    fi
)
```

Check the diff and printed shapes. Only the test inputs, block size, DDP settings and labels should change. Keep this worktree for diagnostics only. The DDP checker exercises two microsteps. The throughput probe uses the full accumulation count.

## 4. If gains disappear

On one GPU use the trace and ablation commands in 2C. The wrapper and previous-version launch below are eight-GPU only. Profile the relevant B/S after unprofiled timing. The wrapper always enables R=64 and both DDP options. With Nsight Systems on PATH, this records two updates after warmup and creates one report per rank.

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

Check `plan.txt` and the materialized model config for eight ranks, the actual B/R/S and DDP choices, accumulation 16 for B=2 or 8 for B=4, BF16 training, FP32 SKA, rank 32, K=1, ridge 0.008 and seed 42. Dry runs write files, so keep their root separate. The local launcher starts torchrun itself. Invoke it once from the allocated node.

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
