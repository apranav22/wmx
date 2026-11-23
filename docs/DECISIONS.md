# Decisions

## Open research decisions (CONTEXT.md §3.5) — awaiting Arnav
Each is a config field with a placeholder marked `# TODO(Arnav): decide` in `configs/frozenlake/base.yaml`.

| Decision | Where | Placeholder |
|---|---|---|
| π₀ smoothing constant | `pi0_eps` | 1e-3 (mix with uniform) |
| Discount γ | `gamma` | 1.0 |
| δ quantile (primary) | `delta_quantiles` | logs 0.5/0.9/0.95/0.99; pick one at analysis |
| Primary x-axis d_imag vs d_real | analysis (Phase 6) | both logged every checkpoint |
| d* definition (fitted argmax vs smoothed empirical) | analysis (Phase 6) | — |
| Fit procedure (seed-mean vs per-seed; raw vs normalized) | analysis (Phase 6) | — |
| ε for the safe-horizon test | analysis (Phase 6) | — |
| Which checkpoint's states define δ for Q3 | analysis (Phase 6) | δ logged at every checkpoint |

## Implementation choices
- **Configs:** plain YAML → frozen dataclasses with no defaults (missing/unknown field = error). Hydra removed.
- **Packaging:** Poetry. Python stays 3.13.7 for Phase 1; revisit (3.11) before Crafter/Minari/TRL.
- **Crafter env:** `experiments/dreamer/` runs in its own Python 3.11 venv (`requirements.txt`; torch from the
  CUDA index), outside the `wmx` package, because crafter + gym 0.26 need `numpy<2`. DreamerV3 is vendored
  (NM512/dreamerv3-torch, PyTorch) rather than the official JAX code: `frozen.py` freezes the WM, clones π₀
  and trains in imagination, which is simpler in PyTorch. JAX is the fallback if `bench.py` is too slow.
- **Terminal states:** the true model reads them from `env.unwrapped.P`; the learned model marks a state terminal
  iff the data contains a transition into it with `terminated=True`. Mass reaching a terminal state leaves the episode.
- **d visits are undiscounted** (trajectory KL is undiscounted) even when γ < 1; returns are discounted.
- **Horizon:** one `H` is both the optimized and the evaluated horizon (exact, from μ₀; no MBPO branching in the
  tabular case). `H` ≤ env time limit, which is 100 for `FrozenLake-v1` even on 8×8.
- **Fill rule "nearest":** copies the seen action in the same state with the smallest cyclic index distance.
  FrozenLake actions are ordered left/down/right/up, so cyclic neighbours are the perpendicular moves.
  If no action in the state was seen, it falls back to a self-loop.
- **Fill rule "optimistic":** jump to the goal with reward 1; the goal is also marked terminal in the model.
- **Data policy:** greedy w.r.t. discounted value iteration on the true model (`data_vi_gamma`=0.99), ε=0.2 random.
- **Optimizer:** plain SGD on softmax logits (initialised at log π₀) with the exact gradient from autograd.
  SGD rather than Adam so that, with the true model, true return is monotone (sanity test 6).
- **Real-env check:** after optimization, the final policy's exact true return must match `mc_episodes` real
  rollouts within 5·max(SE, 1/episodes), and the real-env step counter must have increased. Otherwise the run fails.
- **Reference lines:** π₀ = first row; ceiling = exact optimal return (`ceiling_return`, finite-horizon DP).
  IQL is not run for FrozenLake (the exact optimum is a tighter ceiling); IQL arrives with MuJoCo.
- **Schema:** `M` and `ensemble_disagreement` are empty for tabular runs; extra columns `fill`, `gamma`, `ceiling_return`.
- **Random maps:** `map_name: random` draws a `map_size`² map with gymnasium's `generate_random_map(p=map_p)`,
  fixed by `map_seed` across data seeds. 12x12 and 16x16 use p = 0.85, map_seed 5: optimum 0.79 / 0.81 at H 200 / 400
  (stock 8x8: 0.64). At p = 0.8 the optimum is ≈ 0 (slipping into holes); at p = 0.95 it is ≈ 1 (no risk to exploit).
- **Scaling analysis** (`analysis/scaling.py`): valid cell = ≥ 50% of seeds exploited and ≤ 10% with no peak;
  held-out = largest valid N; pass = |obs − pred| ≤ 1.96 SE. Rules fixed before the HPC sweep.
- **Stage B selection** (`analysis/pick_stage_b.py`): per pilot, the longest run of consecutive valid N (cells with
  ≥ 3 seeds). Every map with ≥ 3 cells runs, smallest first; < 4 cells is marked WEAK. Grid: 12 log-spaced N across
  the window (2 s.f.) × 30 seeds. Every map's result is reported, pass or fail.
  Changed 2026-11-22, before any stage B data: the first rule ran only the widest window (ties to the smaller map).
  With 8x8 and 12x12 tied at one decade, that picked 8x8, where d\* is pinned below d(π\*, π₀) = 3.24. 12x12 has room
  for d\* to move, and the contrast between maps is the result. CPU is free on crunchy1.
  Seeds 0–4 repeat the pilot's seeds where N coincides (window edges), so 25 of 30 are fresh there.
- **Safe-horizon grid:** H ∈ {20..100} (the goal is ≥14 steps away), γ ∈ {0.9..1.0}, three N values.

## VERIFY locations
- `configs/frozenlake/base.yaml` `lr: 1.0` — tune so true return peaks and falls within `steps`.
- `scripts/slurm/array.sbatch` — NYU partition/account lines.
