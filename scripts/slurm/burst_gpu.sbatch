#!/bin/bash
# NYU burst: 1x A100 40 GB, 12 CPU, 85 GB per instance. One array task = K runs of a sweep side by side on that one GPU
# (MuJoCo models are small, so one run alone leaves the A100 mostly idle; K=3-4 cuts GPU-hours per run ~3x).
# Submit with scripts/run/burst_submit.sh, not directly. Runs resume at run granularity (a `done` file is skipped);
# the world model + pi0 cache in results/models/ survives a requeue, the actor-critic phase restarts.
#SBATCH --job-name=wmx-mujoco
#SBATCH --account=csci_ga_3033_125-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=results/slurm/%x-%A_%a.out
set -uo pipefail
source "${WMX_VENV:-/scratch/$USER/wmx-mujoco-venv}/bin/activate"
cd "${WMX_DIR:-/scratch/$USER/wmx-mujoco}"
CFG=$1 K=${K:-4}
TOTAL=$(python scripts/sweep.py "$CFG" --list | wc -l)
export OMP_NUM_THREADS=$(( 12 / K )) MKL_NUM_THREADS=$(( 12 / K ))
echo "host $(hostname)  code $(git rev-parse --short HEAD)  task $SLURM_ARRAY_TASK_ID  K=$K  $CFG ($TOTAL runs)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pids=()
for (( i = SLURM_ARRAY_TASK_ID * K; i < (SLURM_ARRAY_TASK_ID + 1) * K && i < TOTAL; i++ )); do
  python scripts/sweep.py "$CFG" --index "$i" > "results/slurm/${SLURM_JOB_NAME}-${SLURM_ARRAY_JOB_ID}_run$i.log" 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
exit $fail
