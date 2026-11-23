#!/bin/bash
# End-to-end check on CPU (~15 min, no GPU): tiny online run -> frozen WM -> BC pi_0 -> imagination AC with
# real-env evals -> resume -> bench. Usage, from the repo root: bash experiments/dreamer/smoke.sh [OUT]
set -e
R=${1:-runs/smoke}
python experiments/dreamer/train_online.py --size size_xs --extra smoke --device cpu --compile False --logdir "$R/online"
python experiments/dreamer/frozen.py --smoke --size size_xs --device cpu --data "$R/online/train_eps" --out "$R/frozen"
python experiments/dreamer/frozen.py --smoke --size size_xs --device cpu --data "$R/online/train_eps" --out "$R/frozen" \
  --ac_updates 60   # resume from latest_ac.pt and extend
python experiments/dreamer/bench.py --sizes size_xs --batches 4x16 --precisions 32 --updates 3 --device cpu \
  --env_steps 500 --out "$R/bench.jsonl"
echo "smoke ok: $R"
