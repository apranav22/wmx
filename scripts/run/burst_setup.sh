#!/usr/bin/env bash
# One-time wmx setup on NYU burst. Run on a CPU node (GPU instances die after 20 min idle):
#   srun --account=csci_ga_3033_125-2026fa --partition=n2c48m24 --cpus-per-task=8 --time=02:00:00 --pty bash
#   bash burst_setup.sh
# Python 3.11 venv in $WMX_VENV, code in $WMX_DIR: by default /scratch/$USER/wmx-mujoco(-venv), the pranav/rebased
# branch of namesarnav/wmx, kept apart from the Dreamer checkout in /scratch/$USER/wmx and its dreamer-venv.
set -euo pipefail
W=${WMX_DIR:-/scratch/$USER/wmx-mujoco} V=${WMX_VENV:-/scratch/$USER/wmx-mujoco-venv}
mkdir -p /scratch/$USER
[[ -d $W ]] || git clone -b pranav/rebased https://github.com/namesarnav/wmx.git "$W"
cd "$W" && git pull --ff-only
export UV_PYTHON_INSTALL_DIR=/scratch/$USER/.uv-python UV_NO_CACHE=1   # keep uv's Python and cache out of $HOME
[[ -d $V ]] || uv venv --python 3.11 "$V"
source "$V/bin/activate"
uv pip install torch --index-url https://download.pytorch.org/whl/cu126   # CUDA build: ~6 GB venv, on /scratch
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
