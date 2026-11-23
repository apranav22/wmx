#!/bin/bash
# Part (a): online Dreamer; its train_eps/ is the offline dataset. Resumes from latest.pt, so resubmit
# (or let Slurm requeue) after a timeout or shutdown.  Usage: SIZE=size_s STEPS=1.1e6 sbatch online.sbatch
#SBATCH --job-name=dreamer-online
#SBATCH --account=csci_ga_3033_125-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/runs/slurm/%x-%j.out
source /scratch/$USER/wmx/experiments/dreamer/slurm/env.sh
SIZE=${SIZE:-size_s}
python experiments/dreamer/train_online.py --size "$SIZE" --extra burst --envs 4 --steps "${STEPS:-1.1e6}" \
  --logdir "$RUNS/online_$SIZE"
