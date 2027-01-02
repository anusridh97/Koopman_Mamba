# Budget hold — results publication only (2027-01-02)

**The GPU VMs were intentionally stopped after the compute budget was exhausted.** Do not start, allocate, submit, resume, or rerun GPU work until the owner explicitly approves a new budget. Stop any external spot recovery controller if it was armed; it may mistake an intentional stop for preemption. Do not power on a VM just to disable its worker or collect results. Use the CPU-only [results publication procedure](docs/results-publication.md) to backfill existing artifacts from accessible persistent storage, then monitor on a CPU host. The publisher cannot recover inaccessible or lost scratch. All GPU instructions below are historical and suspended during this hold.

# Cody handoff — matched 1.5B context post-training

**The budget hold above remains in effect.** The CPU plan below is safe while the VMs are off. Do not provision an accelerator, enable recovery, schedule a job or pass `--execute` on a paid host until a budget for this study is approved. This section is independent of the old 30B diagnostics and training instructions. Use a separate checkout of `anusridh97/matched-100b-exact-efficiency` at this commit. Never launch from a pretraining supervisor.

## Prepare once

1. Read the [study design](scripts/context_extension/README.md) and [launch guide](scripts/context_extension/RUN.md). Use one host with 1, 2, 4 or 8 local devices. Copy [cuda.example.json](scripts/context_extension/cuda.example.json) or [tpu.example.json](scripts/context_extension/tpu.example.json) to `/scratch/context.json` outside the checkout. Set the actual absolute paths and local device count. Set `out` to a fresh persistent location. An interrupted study needs its original config, checkout and output.
2. Stage the [archived matched final](https://github.com/anusridh97/Koopman_Mamba/blob/b26798db74b8c9985b29e85a1cb25a3ce6b9b263/docs/HANDOFF-2026-12-26-mamba3-matched.md) `f02e4a8f/final` at step 190,734, the two public 1.5B [Mamba-3 MIMO](https://huggingface.co/state-spaces/mamba3-mimo-1.5b) and [SISO](https://huggingface.co/state-spaces/mamba3-siso-1.5b) releases, Llama-3.1 tokenizer and archived validation directory. Keep the 30B snapshot and 1.688B peer out of this study. Check the [exact file identities](scripts/context_extension/identities.py). CUDA uses the lab Mamba-2 environment plus a clean state-spaces/mamba tree at `e9594ce1c732d97440f0332fdc43170a2294dbfa`. TPU can [convert directly from the three original directories](scripts/context_extension/tpu/README.md) on first launch.
3. Supply curated long-document JSONL banks in `source` or a prepared pack in `data`. Keep adjacent held-out documents domain matched and split by document family. The driver packs missing data once. It cannot recover weights or documents from a stopped machine. Supply a frozen `avg7` executable if available. Results without it are provisional.
4. For this **8× H200 full study**, start from [cuda-full.example.json](scripts/context_extension/cuda-full.example.json). Keep eight devices, eight evaluation workers, sharded mode, `eval_batch_tokens` at 524288 and `ska_eval_fast` enabled. Older configs omit these optimizations. Expose eight distinct devices to the driver. Use one host, one driver, a persistent output directory and private local kernel caches. No external process pool is needed.
5. For **8× TPU v6e**, use the TPU examples on one `ct6e-standard-8t` VM with eight local JAX devices. Keep `devices: 8`, `parallel_evals: 1` and `tpu_eval_mode: "sharded"`. One evaluation process owns all eight chips. Use a fresh output separate from CUDA and any previous checkout. Run the [TPU price comparison](scripts/context_extension/RUN.md#one-eight-chip-tpu-host) on CPU using actual whole-host quotes. Advertised Flex-start prices differ across Google's pages. Check the applicable SKU.
6. Choose one cap before launch. The pilot covers 64 updates, 8K training, 32K evaluation and 302M training tokens. For conditional scale-up through 512 updates, 64K training and 256K evaluation, start with [cuda-full.example.json](scripts/context_extension/cuda-full.example.json) or [tpu-full.example.json](scripts/context_extension/tpu-full.example.json). This includes the pilot stages and allows 1.711B training tokens. Allow about 324 GB or 648 GB for checkpoints alone. Sharded CUDA and TPU each process about 2.26B or 17.62B logical evaluation inputs at the caps. TPU also fills the last partial batch. The uncached comparisons process about 2.49B or 19.29B. See the [timing assumptions](scripts/context_extension/RUN.md#eight-h200s) before budgeting.

## One command from the repository root

The **12-hour target is unverified**. Never cut the experiment or impose a 12-hour timeout to hit it. Preview the budget on CPU with `python scripts/context_extension/run.py --config /scratch/context.json`. This only validates the plan. After budget approval, an optional first device check appends `--check-only --execute` and runs gradients, eight validation windows and two dev pairs per model without training. It can use just four 8,193-token development documents. Its results stay under the sibling `out.check-only` path.

After budget approval, the optional [long-context timing comparison](scripts/context_extension/RUN.md#can-the-full-study-finish-in-12-hours) can assess feasibility from prepared dev data before spending on training. It is separate from the study and uses no test rows. A 32K pilot alone cannot establish 256K performance.

For the entire authorized configuration, launch **one** driver outside torchrun or a per-device fan-out. Use the full config from the start. The earlier stages are already included.

```bash
python scripts/context_extension/run.py --config /scratch/context.json --execute
```

The driver verifies inputs, runs preflight, checks archived 2K perplexity, compares direct 8K, a 4K bridge and matched 2K resets for every model, then applies the same continuation decision to all three. It runs memory and interference controls and locks the endpoint before final scoring. An eligible endpoint can show no improvement. Never describe the planned maximum as achieved.

CUDA distributes pairs and windows across individual GPUs. JAX sends whole sequences to the local mesh and keeps each matched pair together in its recovery files. The three preflights and optional external Avg-7 runs are separate. Keep all 64 development pairs, 256 final pairs, 9,276 validation windows, interventions and selection gates. On an approved machine, check `cuda-workers/phase-*/timing.json` or `tpu-workers/phase-*/timing.json` for elapsed seconds, aggregate input tokens/s, device counts and available memory counters. Retain the three check-only outputs for [CUDA–TPU parity](scripts/context_extension/tpu/README.md#compare-cuda-and-tpu-before-using-a-new-port) when comparing real hosts. Report any missing or interrupted phases. Device fit and speed at 256K are unverified.

For eight H200s, inspect `h200-pace.json` after each phase. Report the throughput, projection warnings, parity fallbacks and peak allocations. A projection is not a measured runtime. Only report a sub-12-hour full study when `completed_full_study_under_12h` is true, with any missing downstream checks identified. A resumed, shortened or test-withheld study cannot establish that result.

After interruption rerun that command unchanged. Verified shards on both backends survive a restart. Never reuse an output directory from an earlier code revision. Check the printed attempt log and `done.json` receipts. Inspect `baselines.json`, `step-*.json`, `controls.json`, `endpoint.json` and `summary.json` in the output root. Report the stop reason, 2K retention, observed horizons and censoring, held-out Koopman versus MIMO interaction with its paired interval, SISO contrast, resource use and missing downstream checks. Keep full checkpoints, corpora and private paths off GitHub. The existing results publisher is separate and does not ingest these files.

---

# Archived task — offline SKA diagnostics at 30B tokens

Run only this section for the active matched 1.5B run `d2c55a72`, seed 42. This section is archived while the budget hold above is active. The existing training instructions below are for a separate task. Do not run the trainer, resume, pause, signal workers, edit the live checkout, reuse its allocation, or change its saved state. Do not use a training split as a substitute for validation.

## One submission

Use a separate checkout of `anusridh97/matched-100b-exact-efficiency` at the pushed evaluation commit. From a Slurm submit host outside any training allocation, activate the same CUDA/PyTorch, Mamba, Triton, Ninja and host compiler environment as the run. Submit from the checkout root. The job requests one GPU, four CPUs, 64 GiB host RAM and two hours. Use an H100 or H200 with a separate scheduler allocation. Set site-specific `SBATCH_ACCOUNT`, `SBATCH_PARTITION`, `SBATCH_QOS` and GPU constraints as needed. The Slurm defaults in the script are requests, not measured runtime.

Supply absolute paths on storage shared by the submit and compute nodes.

- `CKPT` is the **completed** `step_N` directory from this run containing `model.pt` and `meta.pt`. Choose the available save closest to 30B tokens. Step 57,500 was the health report endpoint and may have no save. Step 58,000 is 30.41B tokens and 56,000 is 29.36B. Use an archived copy if pruning has removed the relevant step. Never point at a step being written, a rolling resume file or a different run.
- `VAL` is a verified disjoint packed validation directory with the training tokenizer, `meta.json`, `train.bin` (the dataset's filename even for validation), and optional `weights.bin`. Default scoring needs at least 65 × 2,048 tokens for the dataset's length convention. Check source provenance. Path checks alone cannot prove independence.
- `OUT` must be a **new** persistent directory outside training, the checkpoint tree and data. Reserve at least 10 GiB for the copied weights, frozen code and reports. The submitter reads the weights once and retains the copy for reproducibility.

```bash
python -B -m scripts.ska30b --submit \
  --checkpoint "${CKPT:?completed step directory}" \
  --heldout "${VAL:?disjoint packed validation shard}" \
  --output "${OUT:?new evaluation directory}"
```

Append `--train-dir "$TRAIN_SHARD"` when the training shard path is known. It checks for aliased shards, tokenizer mismatch and shared FineWeb source files. Only the validation data supplies model inputs. The command freezes just the two checkpoint files and the committed source **before** queuing, then prints one job ID. Changes in the working tree are excluded. No optimizer state or training code is launched. Use `$OUT/job.txt`, `$OUT/submission.json` and `$OUT/eval-<jobid>.log` to track the job. Keep the same Python environment available on the compute node. The worker uses private kernel caches and refuses distributed execution, multiple visible GPUs and other compute processes on its GPU. If Slurm is unavailable, on a separately reserved idle GPU use the same command without `--submit` on a frozen snapshot. In that mode results go directly to `$OUT`.

## What to read and report

Require a successful job and `$OUT/results/complete.json`. Start with `report.md` and `summary.json` there. Verify the checkpoint step, training code ID (the health report cites `b338d2d`), evaluator commit, config hash, and validation digest in `manifest.json`. Report any difference from the archived source. The loader validates the embedded configuration, step, 29–31B window at 524,288 tokens per update and strict model state. It cannot verify run membership from weights alone.

1. Compare all seven cases on the same 64 fixed sequences at T=2,048, B=1, BF16 backbone and FP32 SKA. For layers 37, 40 and both, set fixed γ from 1.05 to 1.0 or disable that SKA branch while retaining Mamba. Positive paired Δ cross-entropy means the intervention hurt. Report token-weighted loss, Δ and descriptive paired sequence-bootstrap intervals. Inspect `losses.jsonl` for heterogeneity. The final uninstrumented first-example replay must agree within 1e-5 nats and have identical fallback counts.
2. Across all ten SKA layers, compare the 12-step power estimate with direct eigenvalues on the same chunk operators. Compare these with FP64 per-token exclusive-prefix reconstructions at matched boundaries and chunk ends. Inspect raw and γ-scaled radii, singular values and minimum eigenvalue/ridge. At K=1, radius above one alone does not prove recurrence instability. These are sampled mathematical diagnostics, not a bitwise CUDA replay.
3. Trace β, whitening, operator, inverse whitening, value readout, output projection, per-channel LayerScale, residual-to-stream ratio and dominant-channel energy. Look for concentrated gains in 37 and 40 relative to earlier layers. Treat correlations as hypotheses. `layers.jsonl` includes per-head summaries, individual sampled positions and guard windows.
4. Report factor failures, inverse-trace guard only, trace-product guard only and both guards by layer. Counts cover every post-warm block on each probed sequence and must reconcile with the live kernel counters. Compare with the historical 80% carefully because these are held-out inputs. All production repairs stay enabled.

Defaults probe eight evenly spaced baseline sequences, four nonempty-history chunks each, at the start and last token of each sampled chunk. Increase `--sequences`, `--probes` or `--chunks` for a larger paired sample. If a check fails, preserve logs and rerun only the independent evaluation in a fresh directory after diagnosis. Never relax numerical guards or change training based on this run. CPU regression tests are available via `OMP_NUM_THREADS=1 python -m pytest -q code-tests/test_ska30b_*.py`.

---

# Standalone Nebius spot recovery for an existing training job

For a recovery setup request only, follow [docs/spot.md](docs/spot.md) from a separate checkout of this branch. The offline evaluation above does not require a recovery service. Keep the training checkout pinned. Run the read-only check first, with the existing environment and a trusted completed checkpoint.

```bash
python scripts/spot_worker.py check "${JOB:?original matched job directory}"
```

On an active VM, `python scripts/spot_worker.py install "$JOB"` observes this boot and enables strict resume for later boots. Use `--resume-now` only for an interrupted job on an idle machine. Never combine this with a manual restart. The installer prints the check for a separate always-on controller. After a successful check, append `--apply --hours 24` for a 24-hour restart window within the approved allocation. Add `--stop-on-complete` only on a dedicated VM. Cancel the watcher before intentionally stopping the VM. Never change live power or install services as part of an offline evaluation.

---

# Matched 1.5B SKA training on one H200, then eight

Use this procedure for the matched 100B experiment. Optimize **sustained aggregate training tokens/s** subject to the requested numerical contract. An estimate, CPU replay or successful compilation cannot establish GPU parity or a speedup. This task authorizes the staged path below: one-H200 tests, eight-H200 validation, a short real-data pilot, then the fresh matched 100B-token run only if every gate passes. Do not skip gates or start an unverified run.

For the next task use **one H200**. Follow sections 1, 2 and 2A–2C. The original sweep, S=8/S=16 confirmation and unmodified Mamba B=8 control are complete. Recover and commit the two validated local patches, screen B=16, optimize the Mamba projection, and rerun the matched final Mamba control. After the single-GPU exit gate passes, proceed to sections 3–6 on one node of eight H200s. Do not keep searching for marginal single-GPU gains once the required experiments are resolved. Use the measured winner, not a projected TPS.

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

### 2A. Recover, commit and reproduce the two validated local patches

The previous one-H200 experiments are complete. Read the [latest report](docs/benchmarks/h200-1p5b-memory/README.md), [27 trials](docs/benchmarks/h200-1p5b-memory/trials.csv), [earlier sweep](docs/benchmarks/h200-1p5b-sweep/README.md) and [environment](docs/benchmarks/h200-1p5b/environment.txt). Commit 229d379b60786520ebb9eba3b123b44aeded48df contains evidence only; the candidate source is NOT in that commit. The experiments were against dd22052a8d9c3db276de0edc547533baa8e2673a. Do not redo the completed S=8/S=16 confirmation or the unmodified B=8 Mamba control.

| Control / candidate | B/R/S | Median TPS | Peak allocated / reserved GiB |
|---|---|---:|---:|
| Combined paired control | 8/64/8 | 17,155 | 106.79 / 118.24 |
| Loss buffer alone | 8/64/8 | 17,339 | 98.96 / 102.58 |
| Accepted RMSNorm alone | 8/64/8 | 17,426 | 98.19 / 109.35 |
| Both together (local only) | 8/64/8 | 17,608 | 90.36 / 93.70 |
| Unmodified Mamba-2 + SwiGLU | 8/0/0 | 19,918 | 97.10 / 109.18 |

S=16 was only 0.43% faster than S=8 (17,248 vs 17,175) and saved 0.02 GiB reservation, so keep S=8. The combined patch won three of three paired 50-update trials (+2.64% TPS, -15.39% allocated, -20.75% reserved); nine focused tests and 7,091 parity records across two full optimizer updates passed. Those results do not yet validate a clean implementation commit.

1. Recover the exact accepted local loss-buffer and RMSNorm patches, focused tests, full-model checker and logs from the previous experiment's persistent worktrees/LAB or ask the experiment owner for them. Save copies and hashes outside the repository. Never silently substitute the rejected early RMSNorm implementation. If the artifacts cannot be recovered, explicitly mark them missing; independently reconstruct the two changes from the report, add the tests and treat them as new, unverified experiments until they pass the entire gate. Do not claim their implementation is byte-identical to the original experiments.
2. Apply each patch separately, review its diff, and verify in isolation. Loss: after the original BF16 log-softmax, gather only the target values before casting to FP32 and scatter the adjoints into the original BF16 layout; retain weighted reduction, ignored-target handling, all-zero-weight behavior and dtype/rounding. RMSNorm: use the accepted fusion of the last two FP32 products and their backward products; preserve the original reductions and the two separate gradient paths into the residual stream. The earlier merged-gradient experiment failed the accumulated embedding-gradient check. Do not use it.
3. Require the numerical gate below, then commit each independently accepted patch with its tests and checker. Verify the combined implementation from a fresh clean checkout of the actual commits (fresh caches). Repeat three alternating 50-update pairs at B=8/R=64/S=8 against the untouched prepatch source, and verify the combined memory and TPS gains. Record commit IDs, timings, raw results and exact differences from the earlier local measurements. Push only reviewed, verified changes to the existing authorized branch; do not force-push, create a new production branch or overwrite teammates' work. Use the configured repository identity; do not forge authorship.

**Numerical gate for every source optimization in this task.** Use the same seed (42), initialization, batches, B/R/S, deterministic settings, BF16 backbone, FP32 SKA, gradient accumulation, clipping and fused AdamW on both sides. Add focused forward/backward tests at the actual model shapes (including weighted/ignored loss cases and zero, finite/extreme inputs where appropriate); compare tensor bytes including signed zero, dtype, shape, finiteness, input and parameter gradients. Run the entire GPU suite in 2C if SKA is touched, plus targeted regression tests for any shared path changed. For each candidate run the reproducible full-model comparison over two complete optimizer updates on both SKA and Mamba wherever the path is shared: compare per-microstep loss, each accumulated parameter gradient before clipping, gradient norm, updated parameters, AdamW moments, shape/dtype and finiteness; compare fallback counts and routing on SKA. Sequential fresh processes with per-tensor SHA256 of contiguous CPU bytes and stable names avoid holding two models in device memory. Persist the checker, exact commands and raw records in the repository/evidence bundle. No relaxed tolerance is allowed for an exact optimization; two updates are a tested scope, not proof of trajectory equality. Use identical B on both sides of parity; B=8 vs B=16 is a fresh-shape choice, not a bitwise equivalence assertion.

### 2B. Single-H200 optimization and selection

Define the helpers in 2C first. All timing is unprofiled, deterministic, with 32 sequences/update, T=2048, 65,536 tokens/update, seed 42, five warmups and 50 timed updates, and includes backward, clipping and fused AdamW. Keep the same H200/environment, actual parameter counts and optimizer schedule. Use fresh processes and separate caches for each checkout; record fallback counts, peak allocated and reserved GiB, timing medians and ranges. No real-data or distributed run during this single-GPU phase; proceed only after its exit gate.

**B=16 feasibility and throughput.** After the combined patches pass B=8 parity and paired timing, try B=16/R=64/S=8 (two microsteps) in a fresh process with five warmups and two measured updates for the memory/finite-loss screen. If a genuine CUDA OOM occurs, record the failing phase and peak if available; do not count it as a timing result. Do not change the effective batch, sequence length, checkpointing, precision or optimizer to make it fit. If viable, extend shape-specific numerical checks to B=16, including same-shape incumbent/candidate parity. If the full prepatch B=16 control OOMs, use isolated same-shape operator tests, a validated memory-bounded reference for full-model parity if possible, and explicitly label the missing full-model reference; do not promote B=16 under the exact gate until resolved. If feasible and verified, run three 50-update B=8 versus B=16 pairs at the same accepted commit. Rotate order (B=8 first in pairs 1 and 3, B=16 first in pair 2). Compare time/update, not microstep latency. B=16 is a fresh-run experiment; retain B=8 unless B=16 wins beyond measured noise and leaves safe headroom for later DDP. B=4/S=16 is a backup; do not retest completed shapes without a reason.

```bash
STEPS=2 single_probe b16-screen "$CURRENT" 16 64 8 ska
# Inspect b16-screen.json; proceed only if status is ok, after B=16 parity.
STEPS=50
for i in 1 2 3; do
    if (( i == 2 )); then order=(16 8); else order=(8 16); fi
    for b in "${order[@]}"; do
        single_probe "batch-b$b-$i" "$CURRENT" "$b" 64 8 ska
    done
done
```

**Mamba projection GEMM and backward.** The earlier trace and the combined trace had about 97% GPU busy time and 111 ms gaps/update. The annotated control attributed about 1,127 ms to Mamba's 1440 x 6061 input projection GEMM group. Start with that actual operation instead of spending the round on cross-block Cholesky or whole-step CUDA Graphs. Inspect the actual installed Mamba implementation and call sites, version, weights and layouts; use a separate annotated profile to measure shapes/strides/dtypes, fprop, dgrad, wgrad, surrounding casts/copies, epilogues and exposed GPU gaps. Do not assume the entire group is forward FLOPs or sum overlapping spans. At selected B=8 (or a verified B=16) profile both models with the accepted patches. Capture two timed updates after warmup and use the reports in 2C; use Nsight Compute on representative hot kernels only if available (not for TPS timing).

Rank experiments by measured time and try at least two distinct, plausible exact improvements, e.g.:
- Remove redundant contiguous/transpose copies or casts around the projection and backward; reuse exact layouts already produced upstream. Confirm no change to aliasing, gradients or saved tensors.
- Investigate alignment/leading dimensions or persistent weight layout, using the actual rectangular shape. Do not pad/reorder logical operands, fuse altered accumulations, or change the GEMM algorithm unless the full numerical gate proves bitwise equality. Keep any packed weight/transpose synchronized through every optimizer update; no inference-only stale cache.
- Inspect the BF16 GEMM algorithm/workspace and operand delivery; test a deterministic equivalent implementation only if output, dgrad and wgrad bits (including accumulated gradients) match. No TF32, precision switches, split-K/reassociated reductions, or changed accumulation policy to claim a speedup.
- If projection changes cannot pass parity or improve end-to-end timing, investigate neighboring pointwise/layout work with the same gate. Record rejected patch, logs, reason, time and memory. Retain the verified incumbent on a tie; do not force a GEMM replacement.

Use a detached worktree per experiment at the latest verified incumbent, save the patch including new files, and build fresh. Follow 2A numerical gates, then three 50-update alternating pairs at identical B/R/S using pair_one below. Require at least two wins and a median gain outside measured noise; if close extend paired trials rather than selecting on noise. A measurable memory-only benefit may be retained if throughput is non-regressing and the headroom is valuable; label it as such. Reprofile winners, verify combined accepted patches versus the prepatch source, and commit only verified implementations and their tests. If none wins, retain the combined loss/RMSNorm commit and report why.

**Rerun the Mamba control fairly.** The 19,918 TPS reference is unmodified Mamba-2 + SwiGLU, 1,452,562,925 params vs SKA's 1,501,551,805 params. Both must use the same final shared loss/RMSNorm/projection implementation, same software commit (no SKA-specific shared-path differences), B=8 and 65,536 tokens/update. Run three alternating pairs of SKA and Mamba at B=8; if B=16 is a verified viable SKA candidate, also screen/verify Mamba B=16 and run the same comparison if both fit. Report each model's median TPS, allocated/reserved memory and parameter count, SKA/Mamba throughput ratio, and SKA time premium (Mamba TPS / SKA TPS - 1). Compare the new Mamba B=8 result to the old 19,918 only as cross-session context or rerun the old control in paired trials to isolate shared changes. Do not call this Mamba-3.

```bash
STEPS=50
# B=8 is required even if another shape wins. Repeat at 16 only after both models fit and pass gates.
B=8
for i in 1 2 3; do
    if (( i == 2 )); then order=(mamba ska); else order=(ska mamba); fi
    for model in "${order[@]}"; do
        if [[ $model == mamba ]]; then r=0 s=0; else r=64 s=8; fi
        single_probe "final-b$B-$model-$i" "$CURRENT" "$B" "$r" "$s" "$model"
    done
done
```

For memory comparisons, reserve headroom using the maximum observed PyTorch reservation and device-level memory, not just peak allocated. Confirm no other processes and account for non-PyTorch allocations; a single-GPU fit does not guarantee DDP fit.

**Exit gate.** Write $LAB/decision.txt and $LAB/confirmation-summary.txt with historical evidence links (do not rerun the old confirmation), final clean commit, patch provenance, all parity logs, B=16 outcome, all attempted/accepted/rejected projection experiments, paired results including the final matched Mamba control, ranked profiler costs, exact B/R/S shortlist and fallback to B=8 or B=4, memory and predicted scaling limitations. Include the final code diff/commit IDs and environment in a new tracked benchmark report with CSV of all fresh unprofiled trials; do not alter the historical results. Verify the final clean implementation commit again. Commit the report and record the exact final HEAD in $LAB/candidate.sha (keep start.sha unchanged); push to the authorized branch after checking the remote has not advanced, using a normal fast-forward push. If the remote advanced, integrate without overwriting others and rerun affected checks. A missing patch, failed bitwise gate, unexplained OOM, absent Mamba control or unstable timing is a blocker to promotion, not permission to extrapolate. A genuine B=16 OOM or unsuccessful GEMM experiment is an acceptable documented rejection. **Promotion to eight H200s is authorized once this gate passes.** Release the single-GPU allocation, retain its evidence on persistent storage, and proceed to section 3 using the exact verified clean commit. If any required gate fails, stop at the last verified configuration, report the blocker and resolve it before promotion; documented rejections of optional B=16/GEMM experiments do not block the validated B=8 winner. No additional optimization sweep is required.

### 2C. Single-GPU helpers and verification

Run from the repository root after sections 1 and 2. CURRENT is the clean incumbent checkout; update it to the actual clean accepted checkout before subsequent comparisons. Use the same probe harness across both sides, never let the control load candidate source through PYTHONPATH. If a harness change is necessary, use identical hash-verified harness code in both worktrees and document it.

```bash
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
verify_one() {
    local out=$1
    mkdir -p "$out"
    python scripts/check_chol_bitwise.py --sweep 2>&1 | tee "$out/bitwise.log"
    python -m pytest -q -s -rs code-tests/test_chol_block.py code-tests/test_chol_stats.py \
        code-tests/test_chol_wiring.py code-tests/test_blocked_value_readout.py \
        2>&1 | tee "$out/parity.log"
    if grep -Eq '[0-9]+ (skipped|failed|errors?|xfailed)|^SKIPPED' "$out/parity.log"; then
        echo 'Resolve incomplete GPU checks before timing' >&2
        return 1
    fi
}
STEPS=50
single_probe() {
    local label=$1 root=$2 b=$3 r=$4 s=$5 model=$6 mode=${7:-} rc=0
    local log="$LAB/$label.log" cache_id
    root=$(realpath "$root")
    cache_id=$(printf '%s' "$root:$(git -C "$root" rev-parse HEAD)" | sha256sum | cut -c1-16)
    mkdir -p "$CACHE/$cache_id/torch" "$CACHE/$cache_id/triton"
    local -a prefix=() extra=() cfg=(--model-from-run configs/runs/peer/ska-1p5b-matched.yaml)
    [[ $GPU_COUNT == 1 && ! -e $log ]] || return 1
    [[ $model == ska || $model == mamba ]] || return 1
    if [[ $model == mamba ]]; then cfg=(--model_config "$LAB/mamba2.json"); [[ $r == 0 && $s == 0 ]] || return 1; fi
    if [[ $mode == trace ]]; then
        prefix=(nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
                --capture-range=cudaProfilerApi --capture-range-end=stop --output="$LAB/$label")
        extra=(--nsys)
    fi
    (
        cd "$root"
        export PYTHONPATH="$root" TORCH_EXTENSIONS_DIR="$CACHE/$cache_id/torch" TRITON_CACHE_DIR="$CACHE/$cache_id/triton"
        "${prefix[@]}" python -u scripts/probe_pdbs.py "${cfg[@]}" \
            --seq 2048 --pdbs "$b" --effective-batch 32 --deterministic \
            --warmup 5 --steps "$STEPS" --readout-block-size "$r" \
            --chol-block-size "$s" "${extra[@]}"
    ) 2>&1 | tee "$log" || rc=$?
    python - "$LAB/$label" "$b" "$r" "$s" "$STEPS" "$model" "$rc" <<'PY'
from pathlib import Path
from scripts.bench_one_h200 import parse_probe
import json, sys
path = Path(sys.argv[1])
b, r, s, steps = map(int, sys.argv[2:6])
model, rc = sys.argv[6], int(sys.argv[7])
log = path.with_suffix(".log").read_text()
row = parse_probe(log, b, r, s, steps, backbone=model == "mamba")
if rc and not (rc == 1 and row["status"] == "OOM" and "CUDA out of memory" in log):
    raise RuntimeError(f"Unexpected probe exit {rc}")
row.update(B=b, R=r, S=s, model=model, steps=steps)
path.with_suffix(".json").write_text(json.dumps(row))
print(row)
PY
}
pair_one() {
    local tag=$1 left=$2 right=$3 b=$4 s=$5 model=${6:-ska} r=64 i
    if [[ $model == mamba ]]; then r=0; [[ $s == 0 ]] || return 1; fi
    for i in 1 2 3; do
        if (( i == 2 )); then
            single_probe "$tag-new-$i" "$right" "$b" "$r" "$s" "$model"
            single_probe "$tag-old-$i" "$left" "$b" "$r" "$s" "$model"
        else
            single_probe "$tag-old-$i" "$left" "$b" "$r" "$s" "$model"
            single_probe "$tag-new-$i" "$right" "$b" "$r" "$s" "$model"
        fi
    done
    python - "$LAB" "$tag" <<'PY' | tee "$LAB/$tag-summary.txt"
from pathlib import Path
from statistics import median
import json, sys
lab, tag = sys.argv[1:]
pairs = []
for i in (1, 2, 3):
    old, new = (json.loads((Path(lab) / f"{tag}-{side}-{i}.json").read_text()) for side in ("old", "new"))
    print(i, old, new)
    assert old["status"] == new["status"] == "ok", "OOM: reject or document missing control"
    for key in ("params", "B", "R", "S", "model", "steps", "fallback_blocks", "blocks", "fallback_calls", "calls"):
        assert old.get(key) == new.get(key), (key, old, new)
    pairs.append((old["seconds"], new["seconds"]))
old, new = map(median, zip(*pairs))
print("s/update", pairs, "wins", sum(y < x for x, y in pairs))
print(f"Median TPS {65536/old:,.0f} -> {65536/new:,.0f}, speedup {old/new:.4f}x")
PY
}
trace_one() {
    local label=$1 root=$2 b=$3 r=$4 s=$5 model=$6
    STEPS=2 single_probe "$label" "$root" "$b" "$r" "$s" "$model" trace
    test -s "$LAB/$label.nsys-rep"
    for report in cuda_gpu_kern_sum cuda_api_sum nvtx_gpu_proj_sum; do
        nsys stats --report "$report" --format csv "$LAB/$label.nsys-rep" | tee "$LAB/$label-$report.csv"
    done
    if [[ ! -s "$LAB/$label.sqlite" ]]; then
        nsys export --type sqlite --output "$LAB/$label.sqlite" "$LAB/$label.nsys-rep"
    fi
    python scripts/analyze_h200_launches.py "$LAB/$label.sqlite" | tee "$LAB/$label-launches.txt"
}
# Example: clean combined-patch checkout and viable B=8.
trace_one projection-ska "$CURRENT" 8 64 8 ska
trace_one projection-mamba "$CURRENT" 8 0 0 mamba
# After creating a detached worktree, implementing and verifying a candidate:
# STEPS=50 pair_one projection "$CURRENT" "$LAB/ablation-projection" 8 8 ska
# STEPS=50 pair_one projection-mamba "$CURRENT" "$LAB/ablation-projection" 8 0 mamba
```

Use the raw JSON files to summarize three fresh B=8/B=16 trials and three SKA/Mamba trials per feasible shape. Preserve failures and exclude OOM and profiled rows from medians. Extend the checker to the requested B=16 shape explicitly (do not treat the existing B=2/4/8 sweep as coverage). An optional full historical rerun is python -u scripts/bench_one_h200.py "$LAB/one" followed by python scripts/bench_one_h200.py "$LAB/one" --check; it is not required for already completed runs.

## 3. Validate on one node with eight H200s

When the single-GPU exit gate passes, start a fresh allocation and shell on one node with eight H200s. Do not request a 64-GPU allocation. If unavailable, report the queue/capacity blocker and wait for the authorized eight-GPU allocation. Set `export GPU_COUNT=8 ONE_LAB=/absolute/path/to/the/single-GPU-LAB` and set `H200_ROOT` again. Rerun section 1 and the build block at the start of section 2. Skip 2A–2C. Compare environments and investigate version changes before timing.

```bash
[[ $GPU_COUNT == 8 && -s "$ONE_LAB/decision.txt" ]]
test -s "$ONE_LAB/confirmation-summary.txt"
# Consult 2B decision and exact final parity/paired evidence before launching.
cmp "$ONE_LAB/candidate.sha" "$LAB/candidate.sha"
cat "$ONE_LAB/decision.txt"
OUT_DIR="$LAB/verify" bash scripts/check_chol_h200.sh verify
```

Require successful `bitwise.log` and `ddp-bitwise.log` with no skipped GPU checks. Inspect `parity.log` and `ddp.log` for dense tolerance checks. The earlier eight-GPU parity was for older source and the timing stopped in its first control: reuse documentation but not as proof for this commit. Repeat the fixed controls below if not already completed for this exact source/environment, then retest the single-GPU finalists with DDP. Only this stage measures communication and aggregate TPS. Prioritize the final selected shape and its B=8/B=4 fallback; do not rerun a broad sweep for marginal gains.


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
## Optional diagnostic controls: run only to explain regressions/ambiguity.
# probe b2-s8-nosync 2 64 8 --no-sync
# probe b2-s8-views 2 64 8 --gradient-as-bucket-view
# probe b2-s8-neither 2 64 8
# probe b2-s4 2 64 4 "${ddp[@]}"
# probe b2-s16 2 64 16 "${ddp[@]}"
# Screen a shortlist, not the entire grid. Start with B=8/S=8 if selected at 2B.
probe b8-s8 8 64 8 "${ddp[@]}"
# Smaller fallback, only if needed:
# probe b4-s8 4 64 8 "${ddp[@]}"
# probe b4-s16 4 64 16 "${ddp[@]}"
# probe b8-s16 8 64 16 "${ddp[@]}"
# Only if selected and parity-verified on one H200:
# probe b16-s8 16 64 8 "${ddp[@]}"
```

For a fresh run, retest shortlisted B=4, B=8 or B=16 variants with e.g. `probe b4-s16 4 64 16 "${ddp[@]}"`. Retest the finalists at least three times and compare with the same B and DDP options when attributing gains. On OOM, let torchrun terminate its workers and retry the smaller batch in a new process group. Never change the effective batch to fit.

**Numerical scope matters.** Changing B, S, R or DDP reduction timing can change rounding. For strict continuity with the previous fused run, keep B=2, S=8, R=64 and both DDP options. Other settings are fresh-run experiments. The historical run covers B=2/4/8; B=16 needs its own checks. For shared loss, RMSNorm or projection changes, also require same-shape full-model parity with the chosen eight-rank DDP settings, before promoting a distributed candidate. The standard DDP check stays at B=2/S=8. For a different fused finalist at R=64, run the additional checks below. They compare old and new at the **same** settings. They do not prove equality across shapes.

```bash
# Example finalist. NS enables no_sync and BV enables bucket views.
B=4 S=8 NS=1 BV=1
[[ $B =~ ^(2|4|8|16)$ && $S =~ ^(4|8|16)$ && $NS =~ ^[01]$ && $BV =~ ^[01]$ ]]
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

**Eight-GPU promotion gate.** In addition to the Cholesky-specific wrapper, adapt the committed full-model parity checker from 2A to eight ranks at the actual finalist B/R/S, global batch 256, accumulation 32/B, chosen no_sync/bucket-view flags, and identical per-rank input stream and initialization. Compare the unoptimized and optimized source at the same DDP shape for two complete updates: per-rank losses, accumulated gradients, gradient norms, parameters, optimizer moments and fallback counts; fail on any bit mismatch in the requested exact scope. Do not compare different batch shapes as if bitwise identical. Use separate worktrees/caches and the same environment; do not silently import the candidate into the control. If the unoptimized control OOMs at B=16, do not claim full-model parity or promote that shape until resolved; use a verified smaller finalist.

For the final SKA configuration run at least three fresh 50-update trials (five warmups), alternating against an identically shaped prepatch control where it fits, and repeat the final shared-optimized Mamba-2 control at B=8 (and selected B if different and both fit). For Mamba use a matched JSON config from section 2C with no SKA branches, R=S=0, and the same DDP flags, world size and global batch. Keep the 1.5B SKA and Mamba parameter counts explicit. Measure slowest-rank update time, aggregate and per-GPU TPS, peak allocated/reserved and device memory on every rank, fallback counts and rank skew. Report scaling efficiency = aggregate eight-GPU TPS / (8 × measured same-shape single-GPU TPS). A memory OOM, missing parity, unexplained rank skew or nonfinite state blocks promotion; if the largest shape fails, use the verified smaller shape and repeat its checks. If speedup vanishes, use section 4 only to triage; do not spend days tuning or change the scientific settings to chase TPS.

Example final matched B=8 timings on the accepted source (set DDP flags to the verified choice; do not run a shape that failed screening). If B=8 is genuinely infeasible under DDP, document it and run this matched comparison at the selected smaller shape instead. Use the same backbone JSON from section 2C and regenerate it from the final checkout if missing. Repeat at the selected B if different, only if both models fit and pass the required gates.

```bash
test -s "$ONE_LAB/mamba2.json"
STEPS=50 WARMUP=5
# Example verified flags, adjust both models together if required.
ddp=(--no-sync --gradient-as-bucket-view)
probe_mamba() {
    local label=$1 b=$2
    python -m torch.distributed.run --standalone --nproc_per_node=8 \
        scripts/probe_pdbs.py --model_config "$ONE_LAB/mamba2.json" \
        --seq 2048 --pdbs "$b" --effective-batch 256 --deterministic \
        --warmup "$WARMUP" --steps "$STEPS" --readout-block-size 0 \
        --chol-block-size 0 "${ddp[@]}" 2>&1 | tee "$LAB/$label.log"
}
for i in 1 2 3; do
    if (( i == 2 )); then
        probe_mamba "ddp-final-mamba-b8-$i" 8
        probe "ddp-final-ska-b8-$i" 8 64 8 "${ddp[@]}"
    else
        probe "ddp-final-ska-b8-$i" 8 64 8 "${ddp[@]}"
        probe_mamba "ddp-final-mamba-b8-$i" 8
    fi
done
```

Write `$LAB/ddp-decision.txt` with exact final commit, parity and timing log paths, medians, memory/headroom, Mamba comparison, reasons for choosing B/R/S/NS/BV, expected real-data throughput and any limitations. Require a stable winner with at least 10 GiB device-level headroom on each rank as a conservative pilot target; investigate smaller margins before proceeding. Save a compact tracked report/CSV on the authorized branch without rewriting historic results, and pin the actual verified implementation commit (a docs-only follow-up may be separate; do not train from unverified source changes). Only after reviewing every required gate, write the five verified values as one line `B R S NS BV` into `$LAB/ddp-winner.txt` and copy the exact checked-out HEAD to `$LAB/ddp-pass.sha`. These files are evidence of a reviewed pass, not placeholders to create if tests fail. Proceed to section 5 on the same eight-GPU node, or revalidate the exact environment and topology on the replacement node.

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

From the selected clean checkout, override the eight-node YAML. Set `SHARD_DIR` to the actual matched 100B FineWeb shard with `meta.json`, `train.bin` and optional `weights.bin`. Use the eight-GPU winner from the reviewed gate; do not silently use the default B=2 or the one-GPU winner.

```bash
[[ $GPU_COUNT == 8 && -s "$LAB/ddp-decision.txt" && -s "$LAB/ddp-winner.txt" ]]
test "$(git rev-parse HEAD)" = "$(cat "$LAB/ddp-pass.sha")"
read -r B R S NS BV < "$LAB/ddp-winner.txt"
[[ $B =~ ^(2|4|8|16)$ && $R == 64 && $S =~ ^(4|8|16)$ && $NS =~ ^[01]$ && $BV =~ ^[01]$ ]]
export B R S NS BV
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
pilot = resolve_run_spec(root / "pilot.yaml")
assert (pilot.optim.max_steps, pilot.optim.warmup_steps, pilot.optim.effective_batch) == (60, cfg.optim.warmup_steps, 256)
(root / "pilot-run-dir").write_text(str(run_dir_path(root / "pilot", pilot)))
print(shlex.join(LocalLauncher().build_command(pilot, run_dir_path(root / "pilot", pilot))))
PY
python -m experimentation.run "$JOB/run.yaml" --launcher local --run_root "$JOB/dry" --dry_run
python -m experimentation.run "$JOB/pilot.yaml" --launcher local --run_root "$JOB/pilot-dry" --dry_run
```

Check `plan.txt` and the materialized model config for eight ranks, the actual B/R/S and DDP choices, accumulation 16 for B=2, 8 for B=4, 4 for B=8 or 2 for B=16, BF16 training, FP32 SKA, rank 32, K=1, ridge 0.008 and seed 42. Dry runs write files, so keep their root separate. The local launcher starts torchrun itself. Invoke it once from the allocated node.

## 6. Mandatory short real-data pilot, then gated fresh 100B-token run

### 6A. Real-data pilot (60 optimizer updates)

Run the pilot on the same eight H200s with the actual selected build, shard, seed, model, optimizer, B/R/S, DDP options, data workers and global batch. It processes 60 × 524,288 = 31,457,280 tokens, or about four minutes of pure training at 125k aggregate TPS; allow extra time for initialization, filesystem, three checkpoint writes and evaluation. The 60-update cap changes the run identity; retain the 3,815-step warmup and original learning rate/schedule configuration. The launcher derives checkpoint cadence of 20 steps for the pilot. It is a throughput, numerical-health and I/O smoke test, not evidence of convergence or full-LR stability.

Before launching verify actual available disk space for two retained step checkpoints, rolling optimizer/RNG state, atomic save temporary space, final weights and the full-run output. Use durable storage for logs/checkpoints; check the allocation wall time and preemption policy. Do not start if the real shard, tokenizer, weights file (if present), checkpoint destination or authorized allocation is missing. Record GPU topology, available disk/storage, resolved pilot and production specs, source SHA and environment.

```bash
test "$(git rev-parse HEAD)" = "$(cat "$JOB/commit")"
test "$(git rev-parse HEAD)" = "$(cat "$LAB/ddp-pass.sha")"
test -z "$(git status --porcelain)"
test ! -e "$JOB/pilot"
df -h "$JOB" "$SHARD_DIR" | tee "$JOB/pilot-disk.txt"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu,power.draw \
    --format=csv -l 2 > "$JOB/pilot-gpus.csv" &
monitor_pid=$!
rc=0
date -u +%FT%TZ > "$JOB/pilot-start.txt"
python -m experimentation.run "$JOB/pilot.yaml" --launcher local --run_root "$JOB/pilot" \
    2>&1 | tee "$JOB/pilot.log" \
    | awk '{print strftime("%Y-%m-%dT%H:%M:%S"), $0; fflush()}' \
    | tee "$JOB/pilot-timestamps.log" || rc=$?
kill "$monitor_pid" 2>/dev/null || true
wait "$monitor_pid" 2>/dev/null || true
date -u +%FT%TZ > "$JOB/pilot-end.txt"
test "$rc" -eq 0
pilot_dir=$(cat "$JOB/pilot-run-dir")
test -s "$pilot_dir/final/model.pt"
test -s "$pilot_dir/final/meta.pt"
test -s "$pilot_dir/resume.pt"
test -s "$pilot_dir/step_60/model.pt"
```

Read every loss/progress line and SKA fallback window; require all eight ranks finish 60 updates, correct global token/sequence count, finite losses and available gradient/parameter diagnostics, no NaN/Inf, OOM, NCCL errors, repeated recovery, unexpected fallback spike or stalled progress. Zero synthetic fallback need not imply zero real-data fallback: record actual block/layer-call counts, explain any fallback and verify correctness/repair on representative cases before promoting. Check model/optimizer/RNG checkpoint integrity (including saved step 60 and matching step directory; load on CPU if memory permits, not onto the training GPUs). Validate that checkpoint and loss/step metadata refer to the intended commit and spec. If exact resume has not been exercised on this final build and eight-rank setup, perform a separate bounded resume smoke test with a supported checkpoint/interrupt mechanism in a separate pilot directory, keeping the same pilot spec and eight ranks; verify step/sample advance and parity against uninterrupted pilot where feasible. Do not attempt to resume a completed final pilot, alter its max_steps to resume it, or resume pilot weights into production.

Compute both sustained real-data aggregate TPS in repeatable windows after startup (include/exclude save periods explicitly) and end-to-end pilot TPS including checkpoint and evaluation time (31,457,280 / total wall seconds). Use timestamped progress, actual completed updates, and slowest-rank/whole-job wall time, not the final cumulative per-rank TPS alone. Report synthetic vs real-data TPS and rank memory/headroom. If sustained real-data TPS falls below 80% of the verified synthetic result, diagnose dataloader, storage, synchronization and logging overhead, or document an independently justified stable I/O limitation before proceeding. Treat the 80% threshold as a diagnostic, not a numerical correctness test. Require stable loss and fallback rates, working checkpoints, adequate worst-rank memory (target at least 10 GiB free), sufficient persistent storage, and a credible production wall-time/GPU-hour estimate. A short warmup pilot cannot certify convergence or stability at the final learning rate.

Write $JOB/pilot-decision.txt with exact commit/config, log paths, completed updates/tokens, observed losses/diagnostics, fallback counts, per-rank peak memory, minimum headroom, save timings, checkpoint/resume-smoke result, measured real-data TPS, estimated full-run duration and GPU-hours, and explicit PASS/FAIL reasons. A failed pilot stops production; resolve the failure, rerun any affected numerical/DDP tests, and repeat the pilot with a new JOB directory. Do not change hyperparameters/precision/data or silently relax gates. Once the pilot passes all required checks, record SHA of the exact clean verified source in $JOB/pilot-pass.sha and a hash of the production run.yaml in $JOB/pilot-pass-spec.sha256 (run sha256sum "$JOB/run.yaml" > "$JOB/pilot-pass-spec.sha256" from the same persistent path). Never create approval artifacts merely because a process exited zero.

### 6B. Start the fresh matched 100B run after pilot PASS

The staged run is authorized to proceed after the single-GPU, eight-GPU and real-data gates pass. No additional optimization round or separate confirmation is needed for the already authorized training allocation; if GPU-hours, wall time, price/budget or preemption policy are not covered by that allocation, stop and obtain the missing authorization instead of booking new capacity. Confirm enough remaining wall time or an approved resume plan and durable checkpoint destination; production's default 2,000-update saves can lose substantial work on preemption, so check the scheduler's supported checkpoint signal and remaining quota before launching. Report the pass and production ETA to the owner before launch.

Start from seed 42 with the unchanged production spec, NOT the pilot checkpoint. The production spec still runs 190,734 optimizer updates, global batch 256, context 2,048, and the original 3,815-step warmup and cosine schedule. Keep the verified B/R/S and DDP options. Verify the recorded source SHA and config hash; the exclusive directory creation prevents accidentally auto-resuming an earlier run.

```bash
[[ $GPU_COUNT == 8 && -s "$JOB/pilot-decision.txt" ]]
test "$(git rev-parse HEAD)" = "$(cat "$JOB/commit")"
test "$(git rev-parse HEAD)" = "$(cat "$LAB/ddp-pass.sha")"
test "$(git rev-parse HEAD)" = "$(cat "$JOB/pilot-pass.sha")"
sha256sum -c "$JOB/pilot-pass-spec.sha256"
test -z "$(git status --porcelain)"
mkdir "$JOB/train"
python -m experimentation.run "$JOB/run.yaml" --launcher local --run_root "$JOB/train" \
    2>&1 | tee "$JOB/train.log"
test -s "$(cat "$JOB/run-dir")/final/model.pt"
```

During production monitor loss, fallback counts, memory, progress and checkpoint integrity; check early warmup and again as the schedule approaches the full learning rate. Stop safely for numerical failure and retain diagnostics rather than continuing a broken run or changing the scientific configuration.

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
