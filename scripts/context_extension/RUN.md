# Run the matched context study on one host

Use a clean checkout and an idle, allocated GPU or TPU host. The driver manages model jobs on that host. It never allocates machines or changes the existing pretraining run. Run from the repository root, with one driver process. The [methods and individual commands](METHODS.md) cover checkpoint identity and corpus preparation.

## Configuration

Copy [cuda.example.json](cuda.example.json) or [tpu.example.json](tpu.example.json) outside the checkout and edit the paths. For conditional scale-up through 64K training and 256K evaluation, use [cuda-full.example.json](cuda-full.example.json) or [tpu-full.example.json](tpu-full.example.json) from the start. See [TPU import, compilation and tuning](tpu/README.md). The following example uses the pilot budget. Replace the example paths with absolute paths on your machine.

```json
{
  "backend": "cuda",
  "devices": 8,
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

- Use the archived 100B-token matched Koopman final and the two official 1.5B Mamba-3 releases. For CUDA the environment supplies Mamba-2 for Koopman. The clean Mamba repository is prepended to the import path only for MIMO and SISO. The driver uses three concurrent single-GPU evaluation processes at most by default and waits for them before using all selected GPUs for training. Set `parallel_evals` between 1 and the selected device count to control evaluation concurrency. Keep the node-local kernel caches accessible. The CUDA SKA readout defaults to 64 after a numerical preflight. Set `readout` to 0 for the dense path.
- For TPU, change `backend` to `tpu`, remove `mamba_repo`, and set `bases` to three different JAX checkpoint directories. To create missing exports, add `original_bases` with the original three PyTorch directories shown above. An export runs once per missing base before the study. TPU jobs use the selected local devices in one Python process per task. Keep `parallel_evals` at 1 and `readout` at 0. Optional TPU settings are `block` (default 128), `tile` (512) and `micro_tokens` (8192). Changing a setting requires a new study directory. Verify that the intended sequence and batch fit the local devices.
- Both backends accept 1, 2, 4 or 8 devices and a peak `lr` defaulting to 0.00002. The token budget is identical. CUDA honors an existing visible device list.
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

Allow extra space for logs, data, model files, failed attempts and temporary saves. The dry run separately lists the logical input tokens for validation and probes. They exclude compilation, downstream benchmarks, device padding, retries and preflight. In the pilot shown here, the probes consume about 2.26B inference tokens and validation another 228M. Test throughput and available memory before committing to the larger settings. For a short engineering trial use the device check above. Reducing the pair counts alone still leaves the entire training budget in place.

## Decisions, recovery and results

1. Verify inputs, compare the frozen bases with the archive, run device preflight and score unadapted models. A base perplexity mismatch above 1% blocks training. All three models receive each of reset, direct and ladder. Step 16 saves and probes a small development slice. Step 64 scores all arms.
2. Require every model in a schedule to retain 2K perplexity within 1% and, when supplied, Avg-7 within one point of that model's own base. The reset arm must pass too. Choose direct by default. Choose ladder if it is the only eligible schedule or its 8K far-half gain over direct, averaged across architectures, has a positive paired lower 95% bound. Use the same decision for all models.
3. Continue both reset and the selected schedule if the cap allows it and at least one model has a positive lower 95% bound versus reset on far-half gain or eight-way accuracy at the current training length, without a decline beyond 0.005 nats or two accuracy points on the other metric. A failed short-context guard at a later stage falls back to the last eligible stage. With no eligible pilot, the driver withholds the final test.
4. Collect query-first and 32-record development controls plus all four memory interventions on Koopman. Lock the selected endpoint before scoring the final split. Read `summary.json`, `controls.json`, `endpoint.json`, `baselines.json` and the per-stage JSON files. The primary interaction compares Koopman minus MIMO on the selected-versus-reset difference in far-half gain. Intervals resample document pairs. Verify results with independent data orders before treating them as replicated.
5. Relaunch the **same command** after an interruption. The output lock prevents concurrent drivers. Completed tasks have a `done.json` receipt and checked artifacts. The driver reuses complete tasks and reruns a failed task from its previous stage boundary in a new attempt directory. It preserves old logs. A finished repeat checks digests and rebuilds summaries without repeating model jobs. Changed source, config, packed data or saved artifacts require investigating the discrepancy. A new experiment needs a fresh output path. Avoid repeated tuning on a previously inspected test split.
