---
license: mit
pretty_name: wmx Crafter world models and dataset
tags:
- reinforcement-learning
- world-models
- model-based-rl
- crafter
- dreamerv3
size_categories:
- 1M<n<10M
---

# Crafter world models and dataset

Frozen world models, behaviour-cloned π₀ and the offline dataset behind the Crafter results in
[namesarnav/wmx](https://github.com/namesarnav/wmx) (`crafter_results/`, `configs/crafter/*_small.yaml`).
Hosted at **https://huggingface.co/datasets/apranav22/wmx**.

## Contents

| Path | Size | What |
|---|---|---|
| `data/crafter/{obs,action,reward,is_first,is_terminal}.npy` | 13 GB | Flat offline dataset, about 1.05M steps; `obs` is (T, 64, 64, 3) uint8 (see *Provenance*) |
| `models/crafter/N=<N>_seed=<seed>_<key>.pt` | 3 GB, 34 files | `{"model": RSSM state_dict, "pi0": actor state_dict}` for one (size, N, seed) |

`<key>` is the first 10 hex digits of `sha1(repr([cfg[f] for f in WM_FIELDS]))` (`src/wmx/train/crafter.py`), so it
changes with the size and every world-model setting but not with H or the actor-critic settings. Runs that differ only
in H or actor-critic settings share one file.

## Provenance

`data/crafter` is the replay buffer of one online run of the official JAX DreamerV3
([danijar/dreamerv3](https://github.com/danijar/dreamerv3)) on Crafter, made by `scripts/run/crafter.sh dreamer`:
`python dreamerv3/main.py --configs crafter --run.steps 1.1e6` (default seed), then
`scripts/convert_dreamer_replay.py` flattens the replay chunks into these arrays. The DreamerV3 commit was not pinned
(the script clones `--depth 1`), so a rerun gives a different dataset; use these files to reproduce the paper.

## Use

```bash
hf download apranav22/wmx --repo-type dataset --local-dir hf_crafter
ln -s $PWD/hf_crafter/data/crafter data/crafter                     # data_dir in configs/crafter/base.yaml
mkdir -p results/models && ln -s $PWD/hf_crafter/models/crafter results/models/crafter   # model_cache_dir
python scripts/sweep.py configs/crafter/horizon_small.yaml         # finds the cached models, trains only the actor-critic
```

With the files in place the sweeps skip world-model training and behaviour cloning. A config that does not match a
cached key trains its own model (a missing file is not an error). To get one model only:
`hf download apranav22/wmx --repo-type dataset --include "models/crafter/N=300000_seed=0_d92cafb513.pt"`.

## Which file is which

| size | N | seed | file | used by |
|---|---|---|---|---|
| xs | 50k | 0 | `N=50000_seed=0_03a5995882.pt` | data_small, wm_scan_small |
| xs | 50k | 1 | `N=50000_seed=1_b8bf31cd5d.pt` | data_small, wm_scan_small |
| xs | 50k | 2 | `N=50000_seed=2_b9fae8bd9a.pt` | data_small, wm_scan_small |
| xs | 100k | 0 | `N=100000_seed=0_fb95b500aa.pt` | data_small, wm_scan_small |
| xs | 100k | 1 | `N=100000_seed=1_f9cb65d4af.pt` | data_small, wm_scan_small |
| xs | 100k | 2 | `N=100000_seed=2_76cf7a6adc.pt` | data_small, wm_scan_small |
| xs | 300k | 0 | `N=300000_seed=0_61fccf694a.pt` | capacity_small, data_small, wm_scan_small |
| xs | 300k | 1 | `N=300000_seed=1_5965a09933.pt` | capacity_small, data_small, wm_scan_small |
| xs | 300k | 2 | `N=300000_seed=2_7e18e4ef5e.pt` | capacity_small, data_small, wm_scan_small |
| xs | 1M | 0 | `N=1000000_seed=0_e1adb9d835.pt` | data_small, wm_scan_small |
| xs | 1M | 1 | `N=1000000_seed=1_9ea99b5bc9.pt` | data_small, wm_scan_small |
| xs | 1M | 2 | `N=1000000_seed=2_ffc9511c75.pt` | data_small (pending: run still training) |
| s | 50k | 0 | `N=50000_seed=0_7103a5188d.pt` | data_small, wm_scan_small |
| s | 50k | 1 | `N=50000_seed=1_d4e25fc62b.pt` | data_small, wm_scan_small |
| s | 50k | 2 | `N=50000_seed=2_50fa6a6e6e.pt` | data_small, wm_scan_small |
| s | 100k | 0 | `N=100000_seed=0_a03e11738a.pt` | data_small, wm_scan_small (+ pilots) |
| s | 100k | 1 | `N=100000_seed=1_ee02a76d45.pt` | data_small, wm_scan_small (+ pilots) |
| s | 100k | 2 | `N=100000_seed=2_f73648add9.pt` | data_small, wm_scan_small |
| s | 300k | 0 | `N=300000_seed=0_d92cafb513.pt` | capacity_small, data_small, horizon_small, wm_scan_small |
| s | 300k | 1 | `N=300000_seed=1_bf0a53cec5.pt` | capacity_small, data_small, horizon_small, wm_scan_small |
| s | 300k | 2 | `N=300000_seed=2_9c6b0757f3.pt` | capacity_small, data_small, horizon_small, wm_scan_small |
| s | 1M | 0 | `N=1000000_seed=0_dc1f827828.pt` | data_small, wm_scan_small |
| s | 1M | 1 | `N=1000000_seed=1_3ff482bd85.pt` | data_small, wm_scan_small |
| s | 1M | 2 | `N=1000000_seed=2_4009aaf36a.pt` | data_small, wm_scan_small |
| m | 50k | 0 | `N=50000_seed=0_d4c998b7fc.pt` | wm_scan_large |
| m | 100k | 0 | `N=100000_seed=0_95369d6101.pt` | wm_scan_large |
| m | 300k | 0 | `N=300000_seed=0_7945899f80.pt` | capacity_small, wm_scan_large |
| m | 300k | 1 | `N=300000_seed=1_d39bf6361f.pt` | capacity_small, wm_scan_m |
| m | 300k | 2 | `N=300000_seed=2_d3ad7fc981.pt` | capacity_small, wm_scan_m |
| m | 1M | 0 | `N=1000000_seed=0_59dc28c64f.pt` | wm_scan_large |
| l | 50k | 0 | `N=50000_seed=0_50faaeaf97.pt` | wm_scan_large |
| l | 100k | 0 | `N=100000_seed=0_c0a9e8627c.pt` | wm_scan_large |
| l | 300k | 0 | `N=300000_seed=0_4018ea4186.pt` | capacity_small, wm_scan_large |
| l | 1M | 0 | `N=1000000_seed=0_fb95de6cd6.pt` | wm_scan_large |

Not included: actor-critic checkpoints (each sweep run is 3000 updates from a cached model) and the raw DreamerV3
replay. Environment: `requirements-crafter.lock`.

License: MIT (see `LICENSE` in the code repository). Crafter and DreamerV3 are MIT-licensed.
