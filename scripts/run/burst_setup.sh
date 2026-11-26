#!/usr/bin/env bash
# One-time wmx setup on NYU burst. Run on a CPU node (GPU instances die after 20 min idle):
#   srun --account=csci_ga_3033_125-2026fa --partition=n2c48m24 --cpus-per-task=8 --time=02:00:00 --pty bash
#   bash burst_setup.sh
# Python 3.11 venv in /scratch/$USER/wmx-venv (uv, as for dreamer-venv), code in /scratch/$USER/wmx.
set -euo pipefail
W=/scratch/$USER/wmx V=/scratch/$USER/wmx-venv
mkdir -p /scratch/$USER
[[ -d $W ]] || git clone https://github.com/namesarnav/wmx.git "$W"
cd "$W" && git pull --ff-only
[[ -d $V ]] || uv venv --python 3.11 "$V"
source "$V/bin/activate"
uv pip install torch --index-url https://download.pytorch.org/whl/cu126
uv pip install -e . pytest
export MINARI_DATASETS_PATH=$W/data/minari HF_HOME=$W/data/hf
python -m pytest -q -p no:cacheprovider tests/test_vector.py tests/test_sanity.py tests/test_tabular.py
for env in halfcheetah hopper walker2d; do                 # ~3 GB download total
  [[ -f data/$env-medium/obs.npy ]] || python scripts/convert_minari.py "mujoco/$env/medium-v0" "data/$env-medium"
done
python - <<'E'   # BC fits pre-tanh actions with min std 0.05: actions at +-1 become atanh(1-1e-6) = 7.25 outliers
import numpy as np
for e in ("halfcheetah", "hopper", "walker2d"):
    a = np.load(f"data/{e}-medium/action.npy", mmap_mode="r")
    print(f"{e}: {len(a)} steps, fraction of action entries with |a| > 0.999: {(np.abs(a) > 0.999).mean():.4f}")
E
python scripts/sweep.py configs/mujoco/debug.yaml --workers 3     # CPU smoke test, ~1-2 min
echo "setup OK. Next: K=3 scripts/run/burst_submit.sh configs/mujoco/bench.yaml"
