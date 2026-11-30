#!/usr/bin/env bash
# CPU-only setup for Courant CPU servers (crunchy*), for small disk quotas: torch from the CPU wheel index, so none of
# the CUDA wheels poetry.lock pins (the full install is 6.1 GB / ~40K files: 3.0 GB nvidia-*, 1.0 GB triton, 1.1 GB
# CUDA torch; without them the rest is ~1 GB plus the CPU torch wheel). No pip/apptainer caches are kept.
# Trade-off: versions come from pyproject.toml's ranges, not poetry.lock.
# Usage, from the repo root on /scratch:
#   export SIF=$PWD/env/wmx.sif && scripts/run/crunchy_setup.sh
# Keep SIF exported: scripts/run/mujoco.sh etc. then run env/venv inside the container as usual.
source "$(dirname "$0")/_common.sh"
: "${SIF:?export SIF=\$PWD/env/wmx.sif first}"
mkdir -p "$(dirname "$SIF")" env
export APPTAINER_CACHEDIR=/tmp/apptainer-$USER
[[ -f $SIF ]] || apptainer pull "$SIF" docker://python:3.11-slim
rm -rf "$APPTAINER_CACHEDIR"
ctr bash -c 'set -e
  [[ -d env/venv ]] || python -m venv env/venv
  env/venv/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
  env/venv/bin/pip install --no-cache-dir -e . pytest'     # torch>=2.5 is already met by the CPU build: kept
py -c 'import torch; assert torch.version.cuda is None, f"CUDA build {torch.version.cuda}"; print("torch", torch.__version__, "CPU build")'
py -m pytest -q -p no:cacheprovider
echo "disk used:"; du -sh "$SIF" env 2>/dev/null
