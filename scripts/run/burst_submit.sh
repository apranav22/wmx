#!/usr/bin/env bash
# Submit a sweep to NYU burst, K runs per A100 instance.   Usage: K=4 scripts/run/burst_submit.sh configs/mujoco/X.yaml
# Progress: python scripts/sweep.py configs/mujoco/X.yaml --list | grep -c done      Logs: results/slurm/
set -euo pipefail
export WMX_DIR=${WMX_DIR:-/scratch/$USER/wmx-mujoco} WMX_VENV=${WMX_VENV:-/scratch/$USER/wmx-mujoco-venv}
cd "$WMX_DIR"
source "$WMX_VENV/bin/activate"
CFG=$1 K=${K:-4}
TOTAL=$(python scripts/sweep.py "$CFG" --list | wc -l)
TODO=$(python scripts/sweep.py "$CFG" --list | grep -c todo || true)
mkdir -p results/slurm
echo "$CFG: $TOTAL runs ($TODO todo), K=$K per instance -> $(( (TOTAL + K - 1) / K )) array tasks"
K=$K sbatch --export=ALL --array=0-$(( (TOTAL + K - 1) / K - 1 )) scripts/slurm/burst_gpu.sbatch "$CFG"
