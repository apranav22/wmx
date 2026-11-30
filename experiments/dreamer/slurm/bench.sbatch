#!/bin/bash
# Update rates per size / batch / precision and the GPU-hour estimates they imply. ~20 min of one A100.
#SBATCH --job-name=dreamer-bench
#SBATCH --account=csci_ga_3033_125-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/runs/slurm/%x-%j.out
source /scratch/$USER/wmx/experiments/dreamer/slurm/env.sh
python experiments/dreamer/bench.py --out "$RUNS/bench.jsonl"
