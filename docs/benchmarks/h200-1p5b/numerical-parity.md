# Matched SKA numerical checks

Both verification sessions used the same [environment](environment.txt) and commits listed in the [benchmark report](README.md). The pinned comparison tests storage bits of finite outputs and gradients and checks fallback counts. Dense comparisons use tolerances. These checks cover specific inputs and microsteps. Full training trajectories remain untested.

## One H200

The [bitwise checker](../../../scripts/check_chol_bitwise.py) passed all 14 cases, including the jitter retry. For each FP32 block size, seeds 17, 43 and 72 at B=2, T=2,048 and eight heads matched on six tensors per case, with no fallback. At T=139 and three heads, the mixed cases exercised the repair path and matched on all six tensors.

| Cholesky block size | Mixed fallback blocks in each version | Layer calls with fallback |
|---:|---:|---:|
| 4 | 30 / 114 | 1 / 1 |
| 8 | 16 / 60 | 1 / 1 |
| 16 | 8 / 30 | 1 / 1 |

The BF16 SKA block matched on ten tensors at B=2, T=2,048, R=64 and S=8. Both implementations reported zero fallback across 3,968 blocks. Section 2A's pytest suite passed 95 tests with no skips.

## Eight H200s on one node

The [verification wrapper](../../../scripts/check_chol_h200.sh) repeated the 14 bitwise cases and passed its 68-test pytest subset without skips. Both pytest sessions emitted a warning when PyTorch initialized the primary CUDA context for cuBLAS.

The [DDP checker](../../../scripts/check_chol_ddp.py) matched 20 tensors per rank across two BF16 microsteps at B=2, R=64 and S=8. This covered outputs, input gradients, local and synchronized parameter gradients, and matching fallback counts. Gradient bucket views were enabled and the first microstep used `no_sync`.

The separate dense comparison used B=1 over two microsteps. All worst-case relative L2 errors across ranks were below 0.01.

| Quantity | Worst relative L2 |
|---|---:|
| Residual output | 0.00029962 |
| Residual input gradient | 0.00100087 |
| DDP parameter gradient | 0.00347779 |

The first distributed timing trial was interrupted before it reported a measurement. The [timing data](benchmark-results.csv) contains only completed single-GPU runs.
