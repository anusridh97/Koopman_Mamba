# SKA health at 30B tokens · matched 1.5B rerun

**Training remained stable through step 57,500 (30.15B tokens).** Layers 37 and 40 stood out. Their mean estimated spectral radii exceeded 1 in all 70 reports since the restart, and together they accounted for 79% of summed SKA residual norms. The pattern was already present before the interruption.

## Training and operator trends

Each row covers the preceding 2,000 updates, ending at the listed step. Loss is the training loss logged on rank 0. The ratios compare SKA with Mamba.

| End step | Loss | Mean radius | Radius > 1 | Residual norm ratio | Gradient norm ratio | Cholesky fallback |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 2.8321 | 0.955 | 29.1% | 6.10× | 0.58× | 74.7% |
| 20,000 | 2.7403 | 0.955 | 32.6% | 6.12× | 0.62× | 78.8% |
| 30,000 | 2.6970 | 0.959 | 35.6% | 5.57× | 0.64× | 79.3% |
| 40,000 | 2.6726 | 0.963 | 37.2% | 5.11× | 0.70× | 79.6% |
| 57,000 | 2.6417 | 0.968 | 36.4% | 4.52× | 0.75× | 79.9% |
| 57,500 | 2.6409 | 0.968 | 36.6% | 4.49× | 0.77× | 80.0% |

- **Optimization.** Across 17,500 resumed updates, the global gradient norm peaked at 0.525 against a clipping threshold of 1.0. No clipping or nonfinite norms occurred. All ten SKA layers had nonzero projection gradients at every diagnostic snapshot.
- **Conditioning.** In the latest window, per-layer averages of the minimum eigenvalue divided by the ridge ranged from 1.013 to 1.065. The weakest directions remain close to the regularization floor. About four in five Cholesky blocks triggered fallback across 32 GPUs. The rate was already 79.6% before restart. Its runtime cost remains unmeasured.

## Layer breakdown at step 57,500

| Layer | Mean radius | Radius > 1 | Mean absolute gate | Mean residual update norm |
|---:|---:|---:|---:|---:|
| 13 | 0.947 | 25.9% | 0.1145 | 212.1 |
| 16 | 0.963 | 12.1% | 0.4947 | 22.2 |
| 19 | 0.867 | 23.4% | 0.5269 | 31.7 |
| 22 | 0.962 | 20.7% | 0.6612 | 58.2 |
| 25 | 0.969 | 30.1% | 1.1155 | 85.4 |
| 28 | 0.962 | 15.9% | 0.7218 | 98.4 |
| 31 | 0.978 | 33.4% | 0.0430 | 455.5 |
| 34 | 0.972 | 15.8% | 0.1954 | 77.2 |
| **37** | **1.028** | **94.2%** | **0.0046** | **1,492.6** |
| **40** | **1.031** | **94.5%** | **0.0071** | **2,467.1** |

The two smallest gates coincide with the two largest residual updates. A small gate alone is a poor indicator of an inactive branch. A radius above 1 flags potential amplification in a sampled operator. It does not establish model divergence. The 79% share sums per-layer norms, so it cannot quantify the effect on predictions. To measure that effect, compare held-out loss with layers 37 and 40 disabled individually and together at the same checkpoint.

## Measurement notes

Seed 42, run `d2c55a72`, archived training source `b338d2d`. The run resumed at step 40,000 from 32 H200s onto 32 H100s. Microbatch and accumulation changed from 8 × 1 to 2 × 4, preserving 524,288 tokens per update. The analysis uses the resumed records for replayed steps.

Each window averages 200 entries from `metrics/train.jsonl` and eight rank-0 snapshots from `metrics/health.jsonl`, sampled every 250 steps. The last two windows overlap. [SKA diagnostics](../SKA_DIAGNOSTICS.md) estimate radius by power iteration over sampled chunk/head operators, excluding the first chunk. Aggregate radii and fractions weight the ten SKA layers equally. Each ratio averages snapshot ratios of branch means, using per-token residual update norms or globally reduced projection gradient norms before clipping.
