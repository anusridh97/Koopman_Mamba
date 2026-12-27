# Echo (SKA + Mamba-2) vs Mamba-3 — parameter-matched results

Final-checkpoint evaluations for our parameter-matched runs against the released
Mamba-3 checkpoints, all measured by us on the same data with the same harness.
Every number below is produced by `make_tables.py` from the raw files in this
directory; nothing is typed in by hand.

    python3 results/mamba3-matched/make_tables.py

## Main table

| Model | Params | Held-out PPL | LAMBADA PPL | LAMBADA | HellaSwag | PIQA | ARC-E | ARC-C | WinoGrande | Avg-6 | Avg-7 | BoolQ | OBQA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Echo 1.5B matched (ours) | 1,501,551,805 | 9.8835 | 10.70 | 50.92 | 63.12 | 74.97 | 76.30 | 44.88 | 62.83 | 62.17 | 57.75 | 59.39 | 31.20 |
| Mamba-3 MIMO 1.5B | 1,497,082,880 | 9.7044 | 10.83 | 50.84 | 63.20 | 74.48 | 73.15 | 39.93 | 62.59 | 60.70 | 56.71 | 63.76 | 32.80 |
| Mamba-3 SISO 1.5B | 1,494,723,584 | 10.0578 | 11.34 | 49.33 | 61.77 | 73.29 | 73.91 | 41.64 | 61.56 | 60.25 | 56.44 | 63.21 | 33.60 |
| Echo 1.688B peer (ours, oversized) | 1,688,046,968 | 9.6930 | 10.27 | 50.94 | 64.24 | 75.19 | 76.14 | 44.20 | 61.56 | 62.04 | 57.90 | 64.13 | 33.00 |
| Echo 440M matched (ours) | 444,535,352 | 12.6761 | 19.91 | 40.31 | 51.95 | 71.16 | 68.98 | 34.04 | 55.49 | 53.66 | 50.08 | 58.84 | 28.60 |
| Mamba-3 MIMO 444M | — | 12.8569 | 16.21 | 45.35 | 52.48 | 70.02 | 70.33 | 35.75 | 56.04 | 55.00 | 51.08 | 61.07 | 27.60 |
| Mamba-3 SISO 443M | — | 12.8578 | 17.25 | 43.55 | 52.10 | 70.13 | 68.48 | 34.39 | 56.67 | 54.22 | 50.62 | 55.47 | 29.00 |

- **Held-out PPL**: our FineWeb-Edu validation shard: the first 18,022
  documents of `sample/100BT/000_00000.parquet`, drawn from the 20,000 documents
  the training shard skips (18,997,248 tokens scored, Llama-3.1 tokenizer),
  sequence length 2,048. It is NOT comparable to perplexities quoted in the
  Mamba-3 paper, which use a different held-out split — only to the other rows
  here.
- **Downstream**: lm-eval 0.4.13, zero-shot, batch 16, max_length 2,048.
  acc_norm for HellaSwag and ARC-C; acc for the rest, including OBQA (as in
  the Mamba-3 paper, Table 3). Avg-6 = LAMBADA, HellaSwag, PIQA, ARC-E,
  ARC-C, WinoGrande (the average used in every earlier report). Avg-7 adds
  OBQA and is the definition of the paper's "Average" column. BoolQ is
  reported but not averaged (the paper does not evaluate it).
- **"Echo 1.688B peer"** is the first 1.5B-class run. It came out +12.76% over
  Mamba-3 MIMO 1.5B and is NOT a matched comparison; "Echo 1.5B matched"
  (+0.30%) is the run to cite.
- All Echo models trained on the same 100B tokens of FineWeb-Edu (190,734 steps
  × 524,288 tokens), seed 42.

## How each number was produced

| | Echo (ours) | Mamba-3 |
|---|---|---|
| Weights | our `final/model.pt` | `state-spaces/mamba3-{mimo,siso}-*` from the Hub (snapshot hashes in each JSON's `model_args`) |
| Library | this repo | upstream `mamba_ssm` main (`e9594ce`), first on `PYTHONPATH` |
| Perplexity | `experimentation.evaluation.evaluate --mode fineweb_ppl` | `scripts/eval_mamba3_ppl.py` (same dataset, ordering and reduction) |
| Downstream | `experimentation.evaluation.lm_harness_eval --model koopman` | `scripts/lm_eval_ruler.py --model mamba_ssm` |

Run identities: 1.5B matched `ska-1p5b-matched.4bcf38f4/seed42.f02e4a8f`,
440M matched `ska-440m-matched.8afec083/seed42.9bc31a15`, 1.688B peer
`ska-1p5b-peer.9d31b982/seed42.f6bf6e86`. Configs are in `configs/runs/peer/`.

LAMBADA runs as `tasks/lambada_openai_encfg.yaml`: the stock task with only the
dataset config name changed (`default` → `en`) so it loads from the offline
cache. The metric definitions are untouched.

## RULER at 2K: Echo 1.5B matched vs Mamba-3 SISO 1.5B

NVIDIA RULER reference generators and scorer, greedy decoding,
`scripts/ruler_predict.py`, 12 tasks at 2K (`qa_2` has no 2K data), the
identical 50 samples and prompts for both models (verified sample by sample).
Mamba-3 runs on upstream `mamba_ssm` with fixed-length right-padding
(`--pad_to 2176`), which was gated before the run to be token-identical to
unpadded decoding for SISO (job 652647: PASS).

| Task | Echo 1.5B matched | Mamba-3 SISO 1.5B |
|---|---|---|
| niah_single_1 | 100.0 | 98.0 |
| niah_single_2 | 100.0 | 100.0 |
| niah_single_3 | 82.0 | 2.0 |
| niah_multikey_1 | 22.0 | 38.0 |
| niah_multikey_2 | 0.0 | 0.0 |
| niah_multikey_3 | 0.0 | 0.0 |
| niah_multivalue | 55.5 | 40.5 |
| niah_multiquery | 67.0 | 48.5 |
| vt | 18.8 | 6.8 |
| cwe | 1.0 | 4.2 |
| fwe | 27.33 | 51.33 |
| qa_1 | 42.0 | 48.0 |
| **Mean** | **42.97** | **36.44** |

Files: `ruler/ours-1p5b-matched-2k-50/`, `ruler/mamba3-siso1p5b-2k-50/`.

Caveats:
- **niah_single_3 is a format failure for SISO, not a retrieval miss.** On 49
  of 50 samples SISO echoes the question ("the special magic uuid for … ")
  instead of emitting the UUID, under RULER's reference prompt and greedy
  decoding. The Mamba-3 paper reports 81.4 for SISO on this task at 2K
  (Table 4) using lm-eval's RULER implementation, so the gap here is a
  prompt-format effect as much as retrieval. Both models saw identical
  prompts, so the comparison is fair, but do not read 82 vs 2 as a retrieval
  claim.
- **2K is not RULER's standard configuration** (which starts at 4K); both
  models were trained at 2K. Label it as such.
- `ruler/ours-1p5b-matched-2k/` (mean 42.80) is the earlier scoring of the same
  predictions restricted to 31–41 samples per task, to match a since-withdrawn
  MIMO run. Use the 50-sample files above.
- **4K (beyond training length): Echo 16.94** over 13 tasks
  (`ruler/ours-1p5b-matched-4k/`); no Mamba-3 4K run.

**No Mamba-3 MIMO RULER.** The Sep 26 Mamba-3 runs used `mamba_ssm`
v2.3.2.post1, which predates Mamba-3 LM support and corrupts its forward pass
(held-out PPL 11.50 vs 9.70 for MIMO, 10.69 vs 10.06 for SISO), so they are
withdrawn. On upstream, full-prefix decoding recompiles the TileLang MIMO
kernel every token (~13 s/token), and the fixed-length padding workaround is
not exact for MIMO (logit difference 0.15). Upstream open work that may fix
this: PR #1107 (Triton fallback for `Mamba3.step`, SISO), PR #1100 / issue
#1098 (rotary inference kernel bug), branch
`copilot/update-mamba3-kernels-for-tilelang-cache` (MIMO recompile churn).

## Missing / pending

- **Mamba-3 MIMO RULER**: blocked, see above.
- **Echo 440M RULER**: not completed.
- **Param counts for Mamba-3 MIMO 444M and SISO 443M**: not recorded here.

MIMO 444M downstream was rerun on 2026-12-20 at batch 8 with a fresh kernel
cache after two batch-16 attempts (Sep 27) died with CUDA_ERROR_ILLEGAL_ADDRESS;
the rerun completed without error. OBQA for all models ran on 2026-12-17.

## Training curves

`loss_curves/<run>.csv`: `step, train_loss, lr, tokens_per_sec_per_gpu`,
extracted from the Slurm logs, every 10 steps from 10 to 190,730 for all three
runs, with no gaps and no NaN. `train_loss` is the mean over the 10-step logging
window. `tokens_per_sec_per_gpu` is the per-rank throughput averaged since that
job attempt started (it resets at every resume), so it is a rough speed
indicator, not a clean throughput curve.

**Limitations:** these runs logged loss, LR and throughput only. SKA health
metrics (spectral radius, λ_min, gap, write gate, residual ratio) and gradient
norm were **not** recorded during training: the spec-driven launcher did not
pass `--diag_enable`. Intermediate checkpoints were not retained — only
steps 188,000, 190,000 and `final` survive — so those trajectories cannot be
reconstructed. Health can still be measured on the surviving checkpoints, as
end-of-training values.
