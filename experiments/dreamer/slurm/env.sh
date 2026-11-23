# Sourced by the burst job scripts. Code in $WMX, venv and runs on /scratch (home is small and shared).
export WMX=${WMX:-/scratch/$USER/wmx} RUNS=${RUNS:-/scratch/$USER/runs}
source /scratch/$USER/dreamer-venv/bin/activate
cd "$WMX" || exit 1
export OMP_NUM_THREADS=4
echo "host $(hostname)  code $(git rev-parse --short HEAD 2>/dev/null || cat GIT_COMMIT)  job ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null
