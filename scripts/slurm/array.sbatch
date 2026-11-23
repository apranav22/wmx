#!/bin/bash
# One SLURM array task = one run of a sweep. Submit via: python scripts/sweep.py SWEEP.yaml --slurm
#SBATCH --job-name=wmx
#SBATCH --output=results/slurm/%A_%a.out
# Per run on a Mac: 8x8 ~1 min, 12x12 ~3, 16x16 ~12.
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
# VERIFY: add the NYU partition/account lines (e.g. #SBATCH --account=..., #SBATCH --partition=...).
set -euo pipefail
export OMP_NUM_THREADS=1                     # tiny tensors: threads only add overhead
${WMX_RUN:-poetry run} python scripts/sweep.py "$1" --index "$SLURM_ARRAY_TASK_ID" "${@:2}"   # WMX_RUN="uv run" to use uv; extra args, e.g. --group 3
