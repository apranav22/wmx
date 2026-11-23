#!/bin/bash
# Part (b), one cell: frozen WM (cached per N and size), BC pi_0, imagination-only actor-critic. Resumes.
# Usage: sbatch frozen.sbatch N SIZE H SEED [extra frozen.py args, e.g. --stop_after_bc]
#SBATCH --job-name=dreamer-frozen
#SBATCH --account=csci_ga_3033_125-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/runs/slurm/%x-%j.out
source /scratch/$USER/wmx/experiments/dreamer/slurm/env.sh
N=$1 SIZE=$2 H=$3 SEED=$4
python experiments/dreamer/frozen.py --data "${DATA:-$RUNS/online_size_s/train_eps}" --n "$N" --size "$SIZE" \
  --horizon "$H" --seed "$SEED" --wm_dir "$RUNS/frozen/wm_${SIZE}_N$N" \
  --out "$RUNS/frozen/${SIZE}_N${N}_H${H}_s$SEED" "${@:5}"
