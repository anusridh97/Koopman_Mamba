# Koopman Mamba and Mamba-3 context experiment

Use the [one-command driver](RUN.md) for the matched 1.5B study. This appendix gives lower-level CUDA commands for debugging a single component. See the [JAX implementation](tpu/README.md) for TPU. Keep training output separate from all original checkpoints, the checkout, the archive and other training jobs. Bring your own checkpoints and corpus. Device performance and real-checkpoint agreement require accelerator measurements.

## 1. Use frozen sources

For the component commands below, first set KM to the absolute checkout root and change directory to scripts/context_extension. Run with Python 3.11 or newer. Use the lab CUDA environment with PyTorch, compatible mamba-ssm, causal-conv1d, Triton, TileLang, Transformers, tokenizers, NumPy, PyYAML, pytest and the project's dependencies. The archive describes the [reference environment](https://github.com/anusridh97/Koopman_Mamba/blob/b26798db74b8c9985b29e85a1cb25a3ce6b9b263/docs/handoff-env-freeze.txt). Set KM to a separate checkout of [the user's branch](https://github.com/anusridh97/Koopman_Mamba/tree/anusridh97/matched-100b-exact-efficiency). Set M3 to a clean upstream [Mamba checkout](https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa). Make the kernel caches private and node-local.

```bash
set -euo pipefail
cd "${KM:?absolute checkout root}/scripts/context_extension"
git -C "$KM" rev-parse HEAD
test "$(git -C "$M3" rev-parse HEAD)" = e9594ce1c732d97440f0332fdc43170a2294dbfa
export PYTHONPATH="$KM${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
python -m pytest -q test_protocol.py test_adapters.py
python check_kernel.py
python plan.py --steps 64
```

For MIMO and SISO prepend the M3 checkout to PYTHONPATH in a separate shell. For SKA keep the lab's working Mamba-2 installation. Confirm both reproduce the original measurements. Use the archived [handoff](https://github.com/anusridh97/Koopman_Mamba/blob/b26798db74b8c9985b29e85a1cb25a3ce6b9b263/docs/HANDOFF-2026-12-26-mamba3-matched.md) to locate weights and the validation shard. The handoff describes their historical locations, which may have moved.

| KIND | BASE directory contents |
|---|---|
| ska | f02e4a8f/final with model.pt and meta.pt from the 100B matched run |
| mimo | [MIMO 1.5B](https://huggingface.co/state-spaces/mamba3-mimo-1.5b) with config.json and pytorch_model.bin |
| siso | [SISO 1.5B](https://huggingface.co/state-spaces/mamba3-siso-1.5b) with config.json and pytorch_model.bin |

The model binaries and archived validation shard are SHA-256 pinned in identities.py. The distinct 30B snapshot is unsupported. TOK is the local Llama-3.1 tokenizer directory including tokenizer.json. VAL is the archived held-out shard. The script checks the validation binary digest. Set OUT to a fresh persistent experiment root outside the repository, base weights and data. Use a separate output path for every launch.

## 2. Prepare the data once

Choose a maximum training budget **before** packing. Use 64 steps for an isolated pilot. Use 512 to allow continuing the exact optimizer trajectory through 64K. Creating the larger pack does not start training. The manifest hash binds the dev/test rows and future training rows to the run.

The source directory contains train-2048.jsonl, train-8192.jsonl, dev.jsonl and test.jsonl. Add train-16384.jsonl, train-32768.jsonl and train-65536.jsonl if training reaches those lengths. For raw input supply a JSON object with doc_id and text on each line, and pass --tokenizer with the local tokenizer directory. For pretokenized input supply a unique, globally stable string doc_id, tokenizer equal to NousResearch/Meta-Llama-3.1-8B, and tokens equal to the complete list of integer token IDs for one source document. Tokenize with add_special_tokens=False, omitting BOS, EOS and other special tokens. Each document needs at least L+1 tokens. Use 2K input documents for short replay and genuinely continuous long documents for the other files. The initial 4K stage splits the very same 8K source windows as the other arms.

Sort into domain and length strata, deduplicate related sources, split by document family and then shuffle deterministically. Keep adjacent evaluation documents distinct but domain matched. Balance depth within each domain. Use one common held-out cohort long enough for every requested length. If this restricts domains, add a separate 2K–8K cohort for generality. The packer checks duplicate IDs and exact document or window hashes among selected rows. It cannot establish provenance, detect paraphrases or prove that a released base never saw the material. It selects one random contiguous window per document, reads the required number of rows in order and ignores surplus rows. The seed controls cropping. Vary source order upstream for independent replications.

```bash
python plan.py --steps 512 --span 262144 --pairs 256
python plan.py --steps 512 --span 262144 --pairs 256 --src "$SRC" --out "$DATA" --tokenizer "$TOK"
```

The driver pilot uses --steps 64 --span 32768 --pairs 256. It needs 4,096 short and 3,072 long training documents plus 512 dev and 512 test documents. The main development evaluations use the first 64 pairs. Use the same manifest for every arm. Reserve test access until the endpoint is locked. Do not replace missing long material by concatenating unrelated pages.

## 3. Verify on a separate GPU before scaling

The example shows one model. Repeat for each KIND and BASE. Keep one visible idle GPU for the checks. Plan for sufficient CPU RAM for paired gradient snapshots. Use local copies of the checkpoint binaries where possible. Each DDP process verifies its source binary.

```bash
python validate.py --kind "$KIND" --base "$BASE" --val "$VAL" --windows 8
python validate.py --kind "$KIND" --base "$BASE" --val "$VAL"
python preflight.py --kind "$KIND" --base "$BASE" --data "$DATA"
```

Compare the full 9,276-window validation result against the reference. The first 8 windows only test execution. This evaluator uses FP32 master weights and BF16 autocast throughout. The archived Mamba-3 evaluation constructed a BF16 model, so measure and report the numerical difference. Resolve discrepancies before ranking models. The included preflight compares the native model with the rematerialized path on one 2K dev window. Its loose screening limits are absolute CE change below 0.005 nats, relative end-logit error below 2% and global relative gradient error below 5%. These limits do not certify long-sequence equivalence. Repeat parity by length at the largest feasible scale, check a short single-GPU vs distributed update and review changes before any long run.

Optional SKA-only readout optimization follows. After successful checks, use --readout 64 consistently for SKA training, validation and evaluation including the frozen base. It reduces value-prefix memory. The factorization route stays unchanged. Both Mamba-3 variants use the default --readout 0.

```bash
python check_kernel.py --device cuda --lengths 2048 8192
python preflight.py --kind ska --base "$BASE" --data "$DATA" --readout 64
python validate.py --kind ska --base "$BASE" --val "$VAL" --readout 64
```

## 4. Run one bounded arm at a time

Set READOUT to 0 or the separately validated SKA setting. Pick KIND from the table. ARM is reset, direct or ladder. BASE always points to the original checkpoint directory. Each invocation explicitly sets its stopping point. The examples assume eight reserved GPUs on one host for training. Run the base evaluation first with one visible GPU.

```bash
python evaluate.py --kind "$KIND" --base "$BASE" --data "$DATA" --tokenizer "$TOK" \
  --readout "$READOUT" --pairs 64 --lengths 2048 4096 8192 16384 32768 \
  --out "$OUT/$KIND-base.jsonl"
torchrun --standalone --nproc-per-node=8 train.py --kind "$KIND" --arm "$ARM" \
  --base "$BASE" --readout "$READOUT" --data "$DATA" --until 64 \
  --out "$OUT/$KIND-$ARM-64"
```

Start with --until 1 for device smoke testing in a different output directory. To see the step-16 checkpoint use --save-every 16. The script uses a new FP32 AdamW optimizer, fixed 524,288 labels per update, full sequence gradients, activation checkpointing, and 512-row checkpointed CE. The maximum training context is 65,536. Memory fit, kernel compilation and performance at any length need device measurements. The trainer logs global gradient norm before clipping, loss, peak allocation and training-only throughput. Record wall time separately including checks, I/O, compile time and evaluation.

Each saved checkpoint includes weights and optimizer, roughly 18 GB. Nothing is automatically deleted. For an interruption, use the last complete .pt file with --previous and a new --out. The same command also continues a selected arm if a longer pack was prepared. Source, data, LR, device type and world size must match. The example uses the default stable LR. RNG state for potential stochastic kernels is not saved. Check resume consistency before relying on preemptible hardware.

```bash
WEIGHTS="$OUT/$KIND-$ARM-64/step-0064.pt"
python validate.py --kind "$KIND" --base "$BASE" --val "$VAL" --readout "$READOUT" --weights "$WEIGHTS"
python evaluate.py --kind "$KIND" --base "$BASE" --data "$DATA" --tokenizer "$TOK" \
  --readout "$READOUT" --weights "$WEIGHTS" --pairs 64 --lengths 2048 4096 8192 16384 32768 \
  --out "$OUT/$KIND-$ARM.jsonl"
python horizon.py "$OUT/$KIND-base.jsonl" "$OUT/$KIND-$ARM.jsonl"
```

An optional later stage, only after reviewing the stop criteria, can run as follows.

```bash
torchrun --standalone --nproc-per-node=8 train.py --kind "$KIND" --arm "$ARM" \
  --base "$BASE" --data "$DATA" --previous "$WEIGHTS" --readout "$READOUT" \
  --until 128 --out "$OUT/$KIND-$ARM-128"
```

## 5. Interpret paired results

compare.py accepts one file for means, two for A minus B, or four for (A minus B) minus (C minus D). Positive gain differences favor A. Lower raw NLL is better. Results show paired 95% percentile intervals by resampling pairs of documents. Depth-specific accuracies are descriptive. All prompts share the same tokenizer, record count, query ordering and seed within a comparison. Inspect headers for run, arm, update, learning rate and readout consistency. The script cannot verify the scientific choice of contrast.

```bash
python compare.py "$OUT/ska-direct.jsonl" "$OUT/ska-reset.jsonl"
python compare.py "$OUT/ska-direct.jsonl" "$OUT/ska-reset.jsonl" \
  "$OUT/mimo-direct.jsonl" "$OUT/mimo-reset.jsonl"
```

- half_gain measures NLL after truncating to half length minus NLL with full history. swap_gain replaces the oldest half with an unrelated text of the same length. Check absolute NLL too. A drop in short-context quality can inflate a gain.
- acc8 is the mean of two choices among eight possible account codes. both requires both counterfactual answers. top1 uses the full vocabulary. margin is half the change in the true-versus-foil log odds across the twin prompts. Positive margin indicates movement in the right direction. These scores are diagnostics and must not be labeled RULER.
- horizon.py uses the frozen pre-continuation 2K baseline. Its ratio is descriptive, bounded by the lengths tested. It reports any ceiling as right-censored. Compare absolute accuracy across models as well as retention. If 2K accuracy is below 50%, the horizon is uncalibrated. Choose a better format using development data and repeat every model under the same format.
- Repeat with --cue for query-first, or --records 32 for more interference. The choice set stays at eight. For SKA only, repeat at lengths above 2K with --reset ska, mamba, last2 and both. Compare an intact run on those same lengths with each reset. Truncated natural baselines always use a fresh intact suffix.
- The default split is dev. Use --split test with a fresh output path only after selection. Re-run with independent data orders. Use one frozen primary comparison and label the remaining comparisons exploratory.

The driver supports an optional frozen Avg-7 evaluator. External RULER, document QA generation, state-passing comparisons, targeted retrieval training and activation-level instrumentation are separate follow-ups. The [study design](README.md) distinguishes them from the primary experiment.
