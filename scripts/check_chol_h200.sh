#!/usr/bin/env bash
# Run once, inside an allocation with eight visible H200s and the training env.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-all}
case "$mode" in
    verify|bench|all) ;;
    *) echo 'usage: bash scripts/check_chol_h200.sh [verify|bench|all]' >&2; exit 2 ;;
esac
export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=${MAX_JOBS:-2}
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
out=${OUT_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/ska-h200.XXXXXX")}
mkdir -p "$out"
echo "Results in $out"
command -v ninja
python - <<'PY'
import torch
from torch.utils.cpp_extension import CUDA_HOME
from pathlib import Path
if torch.cuda.device_count() < 8:
    raise SystemExit("One node with eight visible GPUs is required")
if not CUDA_HOME or not (Path(CUDA_HOME) / "bin/nvcc").exists():
    raise SystemExit("Load the CUDA toolkit compatible with your CUDA PyTorch build")
print(torch.__version__, torch.version.cuda, [torch.cuda.get_device_name(i) for i in range(8)])
from koopman_lm.kernels.chol_block import _extension
_extension()  # build once, before any DDP launch or timing
PY
launch=(python -m torch.distributed.run --standalone --nproc_per_node=8)
if [[ "$mode" != bench ]]; then
    python -m pytest -q -s -rs code-tests/test_chol_block.py code-tests/test_chol_wiring.py \
        code-tests/test_chol_stats.py \
        2>&1 | tee "$out/parity.log"
    "${launch[@]}" scripts/check_chol_ddp.py 2>&1 | tee "$out/ddp.log"
fi
if [[ "$mode" == verify ]]; then exit 0; fi
python -c 'import mamba_ssm, causal_conv1d'
probe=(scripts/probe_pdbs.py --model-from-run configs/runs/peer/ska-1p5b-matched.yaml
       --seq 2048 --pdbs "${PDBS:-2}" --effective-batch 256 --deterministic
       --warmup "${WARMUP:-5}" --steps "${STEPS:-20}")
run_probe() {
    local label=$1
    shift
    echo "Benchmark $label"
    "${launch[@]}" "${probe[@]}" "$@" 2>&1 | tee "$out/$label.log"
}
readout=(--readout-block-size 64)
ddp=(--no-sync --gradient-as-bucket-view)
run_probe original --readout-block-size 0 --chol-block-size 0
run_probe readout "${readout[@]}" --chol-block-size 0
run_probe ddp_readout "${readout[@]}" "${ddp[@]}" --chol-block-size 0
run_probe fused "${readout[@]}" "${ddp[@]}" --chol-block-size "${CHOL_BLOCK:-8}"
python - "$out" <<'PY' | tee "$out/summary.txt"
from pathlib import Path
import sys
folder = Path(sys.argv[1])
times = {}
for name in ("original", "readout", "ddp_readout", "fused"):
    rows = [line.split() for line in (folder / (name + ".log")).read_text().splitlines()]
    row, = [r for r in rows if len(r) == 9 and r[0].isdigit() and r[2] == "256"]
    times[name] = float(row[6])
    print(f"{name:12} {row[6]} s/update  {row[8]} tok/s total  {row[3]} GiB peak allocated/GPU")
print(f"Cholesky alone, same readout + DDP     {times['ddp_readout']/times['fused']:.3f}x")
print(f"Combined changes vs original settings  {times['original']/times['fused']:.3f}x")
PY
