# Echo (SKA + Mamba-2) vs Mamba-3 — parameter-matched results

Final-checkpoint evaluations for our parameter-matched runs against the released
Mamba-3 checkpoints, all measured by us on the same data with the same harness.
Every number below is produced by `make_tables.py` from the raw files in this
directory; nothing is typed in by hand.

    python3 results/mamba3-matched/make_tables.py

## Main table

| Model | Params | Held-out PPL | LAMBADA PPL | LAMBADA | HellaSwag | PIQA | ARC-E | ARC-C | WinoGrande | Avg-6 | BoolQ | OBQA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Echo 1.5B matched (ours) | 1,501,551,805 | 9.8835 | 10.70 | 50.92 | 63.12 | 74.97 | 76.30 | 44.88 | 62.83 | 62.17 | 59.39 | — |
| Mamba-3 MIMO 1.5B | 1,497,082,880 | 9.7044 | 10.83 | 50.84 | 63.20 | 74.48 | 73.15 | 39.93 | 62.59 | 60.70 | 63.76 | — |
| Mamba-3 SISO 1.5B | — | 10.0578 | 11.34 | 49.33 | 61.77 | 73.29 | 73.91 | 41.64 | 61.56 | 60.25 | 63.21 | — |
| Echo 1.688B peer (ours, oversized) | 1,688,046,968 | 9.6930 | 10.27 | 50.94 | 64.24 | 75.19 | 76.14 | 44.20 | 61.56 | 62.04 | 64.13 | — |
| Echo 440M matched (ours) | 444,535,352 | 12.6761 | 19.91 | 40.31 | 51.95 | 71.16 | 68.98 | 34.04 | 55.49 | 53.66 | 58.84 | — |
| Mamba-3 MIMO 444M | — | 12.8569 | — | — | — | — | — | — | — | — | — | — |
| Mamba-3 SISO 443M | — | 12.8578 | 17.25 | 43.55 | 52.10 | 70.13 | 68.48 | 34.39 | 56.67 | 54.22 | 55.47 | — |

- **Held-out PPL**: our FineWeb-Edu validation shard (documents 0–19,999 of
  `sample/100BT/000_00000.parquet`, 18,997,248 tokens, Llama-3.1 tokenizer),
  sequence length 2,048. It is NOT comparable to perplexities quoted in the
  Mamba-3 paper, which use a different held-out split — only to the other rows
  here.
- **Downstream**: lm-eval 0.4.13, zero-shot, batch 16, max_length 2,048.
  acc_norm for HellaSwag, ARC-C and OBQA; acc for the rest. Avg-6 = LAMBADA,
  HellaSwag, PIQA, ARC-E, ARC-C, WinoGrande (the average used in every earlier
  report). BoolQ and OBQA are reported but not averaged.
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

## RULER (ours only)

NVIDIA RULER reference generators and scorer, greedy decoding,
`scripts/ruler_predict.py`, 1.5B matched checkpoint:

- **2K context: mean 42.80** over 12 tasks. Some tasks have fewer than 50
  samples (31–41) because the generator could not fit every sample under 2K;
  `qa_2` has no 2K data.
- **4K context: mean 16.94** over 13 tasks (50 samples each). The model was
  trained at 2,048 tokens, so 4K is beyond its training length.

Per-task scores are in `ruler/*/summary.csv`.

**No Mamba-3 RULER numbers are reported.** The Mamba-3 RULER runs from Sep 26
used `mamba_ssm` v2.3.2.post1, which predates Mamba-3 LM support and corrupts
the MIMO forward pass (held-out PPL 11.50 vs 9.70 with upstream), so they are
withdrawn. A rerun with upstream is blocked for MIMO: the fixed-length
right-padding the decode loop needs to avoid per-token kernel recompiles is
exact for SISO but not for MIMO (logit difference 0.15).

## Missing / pending

- **OBQA**: running (Slurm job 650917) for all models; to be added here.
- **Mamba-3 MIMO 444M downstream**: the run died with a CUDA illegal-address
  error; perplexity is available.
- **Echo 440M RULER**: not completed.
- **Param counts for the other Mamba-3 checkpoints**: not recorded here; only
  MIMO 1.5B was measured.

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
