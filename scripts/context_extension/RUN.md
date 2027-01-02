# Run the matched context study on one host

Use a clean checkout and an idle, allocated GPU or TPU host. The driver manages model jobs on that host. It never allocates machines or changes the existing pretraining run. Run from the repository root, with one driver process. The [methods and individual commands](METHODS.md) cover checkpoint identity and corpus preparation.

## Configuration

Copy [cuda.example.json](cuda.example.json) or [tpu.example.json](tpu.example.json) outside the checkout and edit the paths. For conditional scale-up through 64K training and 256K evaluation, use [cuda-full.example.json](cuda-full.example.json) or [tpu-full.example.json](tpu-full.example.json) from the start. See [TPU import, compilation and tuning](tpu/README.md). The following example uses the pilot budget. Replace the example paths with absolute paths on your machine.

```json
{
  "backend": "cuda",
  "devices": 8,
  "parallel_evals": 8,
  "cuda_eval_mode": "sharded",
  "eval_batch_tokens": 524288,
  "ska_eval_fast": true,
  "mamba_repo": "/scratch/mamba-e9594ce",
  "bases": {
    "ska": "/scratch/f02e4a8f/final",
    "mimo": "/scratch/mamba3-mimo-1.5b",
    "siso": "/scratch/mamba3-siso-1.5b"
  },
  "tokenizer": "/scratch/f02e4a8f/final",
  "val": "/scratch/tok100b/val",
  "source": "/scratch/long-documents",
  "data": "/scratch/packs/context-64",
  "out": "/scratch/context-study/pilot-01",
  "until": 64,
  "max_length": 32768,
  "dev_pairs": 64,
  "test_pairs": 256
}
```

- Use the archived 100B-token matched Koopman final and the two official 1.5B Mamba-3 releases. For CUDA the environment supplies Mamba-2 for Koopman. The clean Mamba repository is prepended to the import path only for MIMO and SISO. CUDA defaults to sharding evaluations across all selected devices. Set `parallel_evals` between 1 and the device count to limit concurrency. Adjust it when changing the example device count. All workers exit before distributed training begins. Keep the node-local kernel caches accessible. The CUDA SKA readout defaults to 64 after a numerical preflight. Set `readout` to 0 for the dense path.
- For TPU, change `backend` to `tpu`, remove `mamba_repo`, `cuda_eval_mode`, `eval_batch_tokens` and `ska_eval_fast`, and set `bases` to three different JAX checkpoint directories. To create missing exports, add `original_bases` with the original three PyTorch directories shown above. An export runs once per missing base before the study. Use `tpu_eval_mode` set to `sharded` (the default). One Python process owns all local JAX devices for an evaluation phase. Keep `parallel_evals` at 1 and `readout` at 0. Optional TPU settings are `block` (default 128), `tile` (512) and `micro_tokens` (8192). Changing a setting requires a new study directory. Verify that the intended sequence and batch fit the local devices.
- Both backends accept 1, 2, 4 or 8 devices and a peak `lr` defaulting to 0.00002. Training tokens and scored examples are identical. CUDA honors an existing visible device list.
- If `data` already contains a pack, omit `source`. When `data` does not exist, `source` supplies one JSONL file per training length bank plus dev.jsonl and test.jsonl. Use train-2048.jsonl and train-8192.jsonl for the pilot. Add train-16384.jsonl, train-32768.jsonl and train-65536.jsonl for each subsequent stage. Each record contains a unique `doc_id` and either `text` or pretokenized `tokens` with `tokenizer` set to `NousResearch/Meta-Llama-3.1-8B`. Each document must provide at least the bank length plus one token. Dev and test each need twice the larger of the two pair counts, each document at least `max_length + 1` tokens. Keep those two splits disjoint and pre-match distinct adjacent documents by domain. The driver verifies file digests before training. The producer must check document provenance and near duplicates.
- For the optional downstream guard, supply `avg7` as an absolute executable path. It receives `--kind`, `--backend`, `--base`, `--readout`, `--tokenizer`, and `--weights` for continuations. Output a JSON line with numeric `avg7` on a 0–100 scale, using the same frozen seven-task evaluator for every checkpoint. Without this evaluator the driver labels the study provisional. The driver does not run external RULER or QA generation.

## Low-cost device check

Run this first on a new backend or host.

```bash
python scripts/context_extension/run.py --config /scratch/context.json --check-only --execute
```

Omit `--execute` for a plan. The check runs all three base-model preflights, then eight archived validation windows per model and two development pairs at 2K and 8K. It performs no optimization, test scoring or Avg-7 evaluation. The preflight includes a gradient calculation. These tiny probes check execution only and cannot establish quality, full-length memory fit, or archive agreement.

The driver reads an existing pack's development bank. If the configured pack does not exist, supply only `source/dev.jsonl` with four distinct documents of 8,193 or more ordinary tokens each. The temporary study then uses its own small development pack. Model checkpoints, the original validation shard and the tokenizer are still required. TPU exports can be prepared from original weights as in the full study.

Results and reusable check receipts live in a sibling directory formed by appending `.check-only` to `out`. The full experiment uses its own independent receipts and all of its normal quality checks. Each TPU study defaults to a private `.jax-cache` directory within its own output root. If setting `JAX_COMPILATION_CACHE_DIR` explicitly, use only a trusted cache.

## Launch and budget

```bash
python scripts/context_extension/run.py --config /scratch/context.json
python scripts/context_extension/run.py --config /scratch/context.json --execute
```

The first command checks configuration syntax and path separation and prints planned budgets. The second runs everything, including packing and conversion when requested. Use the second command alone for a single launch. The default pilot uses 4,096 replay documents and 3,072 long documents. Select a cap at launch. The driver evaluates a sequence of doublings from 2K through the smaller of four times the current training window and `max_length`. The table assumes full coverage, 64 development pairs and 256 final pairs. It includes all models, reset controls and the pilot comparison.

| Update cap | Final training window | Maximum evaluation | Training tokens | Approximate checkpoint storage |
|---|---|---|---|---|
| 64 | 8K | 32K | 302.0M | 324 GB |
| 128 | 16K | 64K | 503.3M | 432 GB |
| 256 | 32K | 128K | 906.0M | 540 GB |
| 512 | 64K | 256K | 1.711B | 648 GB |

Allow extra space for logs, data, model files, failed attempts and temporary saves. The dry run separately lists the logical input tokens for validation and probes. They exclude compilation, downstream benchmarks, device padding, retries and preflight. In the CUDA pilot, the probes consume 2.031B input tokens and validation another 228M. Test throughput and available memory before committing to the larger settings. For a short engineering trial use the device check above. Reducing the pair counts alone still leaves the entire training budget in place.

## Eight H200s

Launch the same single command above. Use eight unique visible GPUs. A CUDA worker keeps both documents of a matched pair, all its lengths and both counterfactuals together. Each GPU sees a disjoint slice of every checkpoint. Workers keep the original global document indices, depths and seeds. Each worker loads one base per architecture per phase, then loads each required continuation into that model. Mamba-3 runs in a separate interpreter from Koopman. The three initial preflights and optional external Avg-7 hook still run by model. Tiny checks or partial restarts can have fewer active workers.

- The full run retains 64 dev pairs, the 8-pair step-16 check, 256 test pairs and 9,276 validation windows per scheduled checkpoint. The validation backbone can process up to eight windows together. The language head still scores each window separately in 512-token tiles. The driver adds per-window loss sums in original order before exponentiating. Probe rows are checked and merged in global order before the same 5,000 paired bootstrap draws.
- On dev, query-first and 32-record controls reuse matching natural losses and swapped-prefix results. Both changed retrieval prompts are rescored. Memory interventions reuse only the unaffected short and half-length losses. They rerun the full, swapped and two retrieval forwards for every intervention. Frozen bases extend the pilot grid only where needed. No dev rows enter the final split.
- The CUDA examples group independent, equal-length sequences. No padding, sequence packing or truncation is introduced. `eval_batch_tokens` bounds the total for batched probes at 524,288 tokens for Mamba-3 and at most 131,072 for Koopman. The maximum is eight sequences. Longer prompts still run in full, one at a time. Mamba-3 can batch two 256K prompts. Each scalar head sees its original 1 or 256 rows. Only compact scores return to the host at each length.
- For each new probe batch shape, checkpoint and intervention, the worker checks the first group's last 256 hidden vectors against single-sequence forwards. For validation it checks all positions in the first group. A mismatch reverts to the scalar result and disables the affected batching. A CUDA memory error halves the group and retries. A single-sequence memory error stops the run. There is no tolerance, prompt shortening or change to the score definitions. These checks sample the first group of each shape and do not prove parity of all future rows.
- `ska_eval_fast` reuses the prefix buffer for exclusive sums in the matched FP32 inverse-Cholesky path with blocked readout 64. It frees Gram storage before creating the lagged matrices. Prefix order, Cholesky recovery, readout and training stay unchanged. Each new layout and checkpoint first compares an entire readout bitwise with the native implementation. A failed comparison keeps that layout on the native path.
- Both switches default off when omitted. Set `eval_batch_tokens` to 0 and `ska_eval_fast` to false to obtain the previous sharded reference. To audit against whole-checkpoint execution in a separate output, also set `cuda_eval_mode` to `jobs`. Set `parallel_evals` to 3 to reproduce the original scheduling policy. Keep the data, weights, precision and sample counts fixed. A config change requires a fresh output.

### Planning estimates for one data order

| Study through cap | Original 3 workers | 8 whole jobs at once, at most | 8 sharded workers with reuse | Evaluation alone after sharding |
|---|---:|---:|---:|---:|
| Pilot | 7.89 h | 5.66 h | 4.01 h | 1.96 h |
| Full including pilot stages | 54.52 h | 35.20 h | 23.23 h | 15.29 h |

This table assigns **no unmeasured speedup** to the new kernels or batching. These projections assume 80,000 training tokens/s across the node, 40,000 evaluation input tokens/s per active GPU at all lengths, similar model speeds, and 1 h or 2 h of overhead. They exclude interruptions, external Avg-7 and extra data orders. Real timings depend on model, context length, kernel compilation and storage. The training and evaluation caps assume all continuation gates pass. The full run uses its own final test once. Do not add a standalone pilot to the full estimate.

The CPU planner prints the same comparison under `cuda_projection`. To substitute measured rates use the following command with the appropriate overhead allowance. Avoid counting load time twice if it is already in the throughput.

```bash
python scripts/context_extension/eval_budget.py --config /scratch/context.json --train-tps 80000 --eval-tps 40000
```

Each completed CUDA phase saves one `cuda-workers/phase-*/timing.json` with wall time including process startup and merge, aggregate input tokens/s, worker count and maximum PyTorch allocation on one GPU. The token count covers logical forwards for the completed shards. Repeated parity checks and failed batches take wall time but add no logical tokens. Inspect `optimization` for audit inputs, memory retries and fallbacks. The `probes_by_model_and_length` rates divide logical inputs by summed worker seconds within each bucket, including any uncached shorter references. Per-shard receipts under `parts/` record input counts, elapsed seconds, peak allocations and digests. Sum phase times for completed evaluation phases only. Concurrent worker times overlap. Report failed attempts, preflights, downstream scoring and training separately.

For spot recovery, repeat the original command. Completed shards are verified before merging. Long probes checkpoint progress in groups of up to four pairs per worker at 256K. An incomplete group reruns. Keep the same source, config and inputs. Investigate any checksum mismatch before proceeding.

### Can the full study finish in 12 hours?

The 512-step plan includes 1,711,276,032 training tokens and 17,616,896,000 logical evaluation inputs. The busiest of eight workers handles 2,202,142,720 evaluation inputs across all barriers. At equal rates, 128K and 256K together account for 68.6% of evaluation time. The 12-hour target is **unverified**. Time never affects experiment selection, scheduling gates or test access.

| Training tokens/s across 8 GPUs | Training hours | Evaluation hours available with 2 h overhead | Minimum whole evaluation tokens/s per GPU |
|---:|---:|---:|---:|
| 80,000 | 5.94 | 4.06 | 150,739 |
| 100,000 | 4.75 | 5.25 | 116,595 |
| 120,000 | 3.96 | 6.04 | 101,298 |
| 140,000 | 3.40 | 6.60 | 92,619 |

At 80k training and 80k evaluation the projected total is 15.59 h. At 120k training and 105k evaluation it is 11.79 h. Neither example is a hardware result. Use the full CUDA config for the following CPU previews.

```bash
python scripts/context_extension/h200_target.py --config /scratch/context.json --hours 12
python scripts/context_extension/h200_bench.py --config /scratch/context.json
```

**Optional feasibility check after budget approval.** With a prepared pack containing at least 16 dev documents of 262,145 tokens each, run the following comparison on the authorized host. The first command uses eight H200s. The second runs on CPU. Replace the output path if you changed `out`.

```bash
python scripts/context_extension/h200_bench.py --config /scratch/context.json --execute
python scripts/context_extension/h200_target.py --config /scratch/context.json --benchmark /scratch/context-study/cuda-full-01.bench/summary.json --train-tps 80000 --overhead-hours 2
```

The comparison runs dev preflights and the three frozen checkpoints at 128K and 256K on eight dev pairs. Each phase processes 78,741,504 logical inputs. The reference runs first, so warm caches may favor the candidate. The comparison withholds speedup on any header or row difference. It writes `<out>.bench/summary.json` with phase times including startup, per-model peak allocation and slowest worker rates. It neither trains nor scores test data. Completed phases are verified on restart. An interrupted phase is retimed in full. Budget separately for this optional run.

The calibrated scenario uses the slowest optimized shard for each model. Those times include the first-group checks and exclude model loading. Validation, resets, shorter contexts and trained weights can behave differently. To enter independent rates instead, pass `--ska-tps`, `--mimo-tps` and `--siso-tps` in place of `--benchmark`. Count each overhead once.

The normal one-shot driver writes `h200-pace.json` at evaluation barriers. Early projections assume the observed rates persist and include only time already spent outside training and evaluation. Check warnings about unmeasured lengths and future overhead. To budget total overhead separately, use `python scripts/context_extension/h200_pace.py --out /scratch/context-study/cuda-full-01 --extra-hours 2`. Only a fresh, fully timed standard run through 512 updates, 256K evaluation and final testing gets a `full_study_wall_hours` and a strict `completed_full_study_under_12h` result. Wall time starts at driver invocation and includes any configured downstream hook. It excludes prior staging, allocation and separate benchmarks. Report provisional status when Avg-7 is unavailable.

## One eight-chip TPU host

Use [tpu.example.json](tpu.example.json) or [tpu-full.example.json](tpu-full.example.json) with the same one-command launch. Use a [single VM with eight local chips](https://docs.cloud.google.com/tpu/docs/v6e), for example `ct6e-standard-8t`. A two-VM 2×4 slice requires a different launcher. The optimized JAX evaluation uses the same checkpoints, pair counts, interventions, holdout and order of decisions as CUDA. The TPU path already split documents across the local mesh before this change.

For CPU-only planning with example whole-host prices in USD per hour, run the following from the repository root. Substitute the actual TPU config, rates and quotes.

```bash
python scripts/context_extension/tpu_budget.py --config /scratch/context.json --hourly 10.80 --h200-hourly 24
```

| Study through cap | Old TPU evaluation schedule, total | Optimized v6e total | Optimized v6e evaluation | Optimized H200 total |
|---|---:|---:|---:|---:|
| Pilot | 7.58 h | 7.26 h | 3.20 h | 4.01 h |
| Full including pilot stages | 43.01 h | 40.64 h | 24.99 h | 23.23 h |

These scenarios use the original v6e assumptions of 40,800 training tokens/s and 195,840 evaluation tokens/s for the host. They correspond to assumed 5% and 8% utilization at 6N and 2N FLOPs/token for a 1.5B model. They include a 2 h or 4 h overhead allowance. Only the removed forwards earn a time reduction in these estimates. Model reuse, compilation caching and overlap still need timing. No accelerator performance is inferred from CPU tests.

- Set `--train-tps` and `--eval-tps` to TPU **host** rates, including padded inputs, plus `--overhead-hours`. Use `--h200-train-tps` for the whole GPU host and `--h200-eval-tps` per active GPU. Set `--h200-overhead-hours` separately. Avoid double counting overhead already reflected in a rate.
- The comparison uses one order and assumes every gate passes. Queueing, retries, external Avg-7, storage and transfers are extra. Compare the [TPU rate card](https://cloud.google.com/tpu/pricing) with [DWS pricing](https://cloud.google.com/products/dws/pricing) and check the actual [Nebius spot quote](https://nebius.com/spot-prices). Multiply chip-hour prices by eight. The two Google tables can disagree.
- Inspect [the TPU worker and recovery details](tpu/README.md#sharded-evaluation). At 256K a shape check cannot establish 32 GiB memory fit or the actual speed. Log parity, the compiler memory estimates and the observed counters separately.

## Decisions, recovery and results

1. Verify inputs, compare the frozen bases with the archive, run device preflight and score unadapted models. A base perplexity mismatch above 1% blocks training. All three models receive each of reset, direct and ladder. Step 16 saves and probes a small development slice. Step 64 scores all arms.
2. Require every model in a schedule to retain 2K perplexity within 1% and, when supplied, Avg-7 within one point of that model's own base. The reset arm must pass too. Choose direct by default. Choose ladder if it is the only eligible schedule or its 8K far-half gain over direct, averaged across architectures, has a positive paired lower 95% bound. Use the same decision for all models.
3. Continue both reset and the selected schedule if the cap allows it and at least one model has a positive lower 95% bound versus reset on far-half gain or eight-way accuracy at the current training length, without a decline beyond 0.005 nats or two accuracy points on the other metric. A failed short-context guard at a later stage falls back to the last eligible stage. With no eligible pilot, the driver withholds the final test.
4. Collect query-first and 32-record development controls plus all four memory interventions on Koopman. Lock the selected endpoint before scoring the final split. Read `summary.json`, `controls.json`, `endpoint.json`, `baselines.json` and the per-stage JSON files. The primary interaction compares Koopman minus MIMO on the selected-versus-reset difference in far-half gain. Intervals resample document pairs. Verify results with independent data orders before treating them as replicated.
5. Relaunch the **same command** after an interruption. The output lock prevents concurrent drivers. Completed tasks have a `done.json` receipt and checked artifacts. The driver reuses complete tasks and reruns a failed task from its previous stage boundary in a new attempt directory. It preserves old logs. A finished repeat checks digests and rebuilds summaries without repeating model jobs. Changed source, config, packed data or saved artifacts require investigating the discrepancy. A new experiment needs a fresh output path. Avoid repeated tuning on a previously inspected test split.
