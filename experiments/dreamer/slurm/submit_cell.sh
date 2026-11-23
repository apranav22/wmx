#!/bin/bash
# One cell: a job that trains + caches the frozen WM and pi_0, then one actor-critic job per seed after it.
# Usage (from this folder): bash submit_cell.sh N SIZE H "0 1 2"
set -e
N=$1 SIZE=$2 H=$3 SEEDS=$4
WM=/scratch/$USER/runs/frozen/wm_${SIZE}_N$N
dep=""
if [ ! -f "$WM/wm.pt" ] || [ ! -f "$WM/pi0.pt" ]; then
  jid=$(sbatch --parsable frozen.sbatch "$N" "$SIZE" "$H" 0 --stop_after_bc)
  dep="--dependency=afterok:$jid"
  echo "wm/pi0 job $jid"
fi
for s in $SEEDS; do echo "seed $s job $(sbatch --parsable $dep frozen.sbatch "$N" "$SIZE" "$H" "$s")"; done
