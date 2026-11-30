# Vendored: NM512/dreamerv3-torch

- Source: https://github.com/NM512/dreamerv3-torch (MIT, see LICENSE)
- Commit: 6ef8646d807cd10ce0c88e10a7e943211e7fc44c
- Dropped: `imgs/`, `Dockerfile`, `xvfb_run.sh`. `requirements.txt` is kept for
  reference only; its pins are stale (see `experiments/dreamer/README.md`).

Our code lives outside this folder (`experiments/dreamer/`). Local patches, kept minimal:

1. `configs.yaml`, `crafter` block: `step: 1e6` -> `steps: 1e6` (typo; the key was ignored).
2. `configs.yaml`, `crafter` block: `value: {layers: 5}` -> `critic: {layers: 5}`
   (the code reads `config.critic`; the `value` key was ignored, so the critic had 2 layers).
3. `envs/crafter.py`: `log_achievement_<name>` is 1.0 on the step the achievement is
   first unlocked in the episode, else 0.0, so its episode sum is a 0/1 success flag.
   Upstream logged the cumulative unlock count at every step.
4. `envs/crafter.py`: `is_first`/`is_last`/`is_terminal` spaces use bounds (0, 1) instead
   of (-inf, inf); gym 0.26 refuses infinite bounds for uint8. Only the shapes are used.

Not patched but worth knowing: `dreamer.py`'s `__main__` uses `ruamel.yaml.safe_load`,
which ruamel >= 0.18 removed. Launch through `experiments/dreamer/train_online.py`.
