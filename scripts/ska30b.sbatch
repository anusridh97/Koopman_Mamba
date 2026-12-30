#!/usr/bin/env bash
#SBATCH --job-name=ska30b-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00

# Submit from a separate checkout at the repository root, in the CUDA training environment.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=42
test -f scripts/ska30b/__main__.py || { echo "Submit from the repo root" >&2; exit 2; }
exec python -B -u -m scripts.ska30b "$@"
