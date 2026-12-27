#!/usr/bin/env bash
# Run once, inside an allocation with eight visible H200s and the training env.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-all}
case "$mode" in
    verify|bench|compare|all) ;;
    profile) command -v nsys || { echo 'Load Nsight Systems to profile' >&2; exit 2; }
             STEPS=${STEPS:-2} ;;
    *) echo 'usage: bash scripts/check_chol_h200.sh [verify|bench|compare|profile|all]' >&2; exit 2 ;;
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
if [[ "$mode" == verify || "$mode" == all ]]; then
    python scripts/check_chol_bitwise.py 2>&1 | tee "$out/bitwise.log"
    python -m pytest -q -s -rs code-tests/test_chol_block.py code-tests/test_chol_wiring.py \
        code-tests/test_chol_stats.py code-tests/test_blocked_value_readout.py::test_packed_readout_bitwise \
        2>&1 | tee "$out/parity.log"
    "${launch[@]}" scripts/check_chol_ddp.py --bitwise 2>&1 | tee "$out/ddp-bitwise.log"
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
fused=("${readout[@]}" "${ddp[@]}" --chol-block-size "${CHOL_BLOCK:-8}")
if [[ "$mode" == profile ]]; then
    # One capture per worker, so a fast rank cannot truncate a slower peer's trace.
    echo 'Use unprofiled compare runs for throughput. Nsight adds tracing overhead.'
    "${launch[@]}" --no-python nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        --output="$out/fused-rank%q{LOCAL_RANK}" \
        python -u "${probe[@]}" "${fused[@]}" --nsys 2>&1 | tee "$out/profile.log"
    for rank in {0..7}; do
        [[ -s "$out/fused-rank$rank.nsys-rep" ]] || { echo "Missing rank $rank trace" >&2; exit 1; }
    done
    exit 0
fi
if [[ "$mode" == compare ]]; then
    # The probe prepends its checkout root to sys.path. Run the same script
    # from a temporary tree so only koopman_lm comes from the baseline.
    base=$(mktemp -d "${TMPDIR:-/tmp}/ska-base.XXXXXX")
    trap 'rm -rf -- "$base"' EXIT
    python - "$base" <<'PY'
from pathlib import Path
import shutil
import sys
from scripts.check_chol_bitwise import copy_baseline

base = Path(sys.argv[1])
shutil.copytree("koopman_lm", base / "koopman_lm", ignore=shutil.ignore_patterns("__pycache__"))
copy_baseline(base / "koopman_lm/kernels")
(base / "scripts").mkdir()
shutil.copyfile("scripts/probe_pdbs.py", base / "scripts/probe_pdbs.py")
PY
    (cd "$base" && python -c 'from koopman_lm.kernels.chol_block import _extension; _extension()')
    (probe[0]="$base/scripts/probe_pdbs.py"; run_probe baseline "${fused[@]}")
    cases=(baseline fused)
else
    run_probe original --readout-block-size 0 --chol-block-size 0
    run_probe readout "${readout[@]}" --chol-block-size 0
    run_probe ddp_readout "${readout[@]}" "${ddp[@]}" --chol-block-size 0
    cases=(original readout ddp_readout fused)
fi
run_probe fused "${fused[@]}"
python - "$out" "${cases[@]}" <<'PY' | tee "$out/summary.txt"
from pathlib import Path
import sys
folder = Path(sys.argv[1])
times = {}
for name in sys.argv[2:]:
    rows = [line.split() for line in (folder / (name + ".log")).read_text().splitlines()]
    row, = [r for r in rows if len(r) == 9 and r[0].isdigit() and r[2] == "256"]
    times[name] = float(row[6])
    print(f"{name:12} {row[6]} s/update  {row[8]} tok/s total  {row[3]} GiB peak allocated/GPU")
if "baseline" in times:
    print(f"Fused vs previous fused baseline       {times['baseline']/times['fused']:.3f}x")
else:
    print(f"Cholesky alone, same readout + DDP     {times['ddp_readout']/times['fused']:.3f}x")
    print(f"Combined changes vs original settings  {times['original']/times['fused']:.3f}x")
PY
