# Decisions

## Open research decisions (CONTEXT.md §3.5) — awaiting Arnav
Every one is a config field marked `# TODO(Arnav): decide`. The placeholders let the code run; none is a recommendation.

| Decision | Where | Placeholder |
|---|---|---|
| Primary x-axis: d_imag vs d_real | `configs/analysis.yaml` `x_axis` | d_real (both are logged every checkpoint) |
| δ quantile (primary) | `configs/analysis.yaml` `delta_quantile`; runs log `delta_quantiles` | 0.95 (logs 0.5/0.9/0.95/0.99) |
| Which checkpoint's states define δ for Q3 | `configs/analysis.yaml` `delta_checkpoint` | first (π₀'s states) |
| d* definition | `configs/analysis.yaml` `d_star` | fit (argmax of the fitted form) |
| Fit procedure: seed-mean vs per-seed | `configs/analysis.yaml` `fit_mode` | pooled (one fit on all seeds' points) |
| Raw vs normalized return | `configs/analysis.yaml` `normalize` | false |
| ε for the safe-horizon test | `configs/analysis.yaml` `eps` | 0.01, 0.05, 0.1 |
| π₀ smoothing | `pi0_eps` in each task's base config | FrozenLake 1e-3, Crafter 0.01, MuJoCo 0.05 (min std), Sokoban 0.01 |
| γ per environment | `gamma` in each task's base config | FrozenLake 1.0, Crafter 0.997, MuJoCo 0.99 |
| Actor entropy bonus | `entropy` (Crafter, MuJoCo) | 3e-4 (larger keeps π near π₀ and limits d) |
| Crafter pilot gate thresholds | `scripts/pilot_gate.py` `MIN_SPEARMAN`, `EDGE` | 0.5, 0.1 |
| Disagreement onset threshold | `configs/analysis.yaml` `disagreement_kappa` | 0.5 |
| MOPO λ range | `configs/mujoco/mopo.yaml` | 0, 0.1, 0.3, 1, 3 |
| GRPO KL penalty | `configs/sokoban/base.yaml` `kl_coef`, swept in `grpo.yaml` | 0 (swept 0, 0.01, 0.1) |
| Sticky levels, Push-T friction levels | `configs/ablations/sticky.yaml`, `pusht.yaml` | 0–0.5; default, 0.2, 1, 3 |
| Ablation behavior noise | `scripts/run/ablations.sh` `EPS` | 0.2 |
| IQL settings on Crafter | `configs/baselines/iql_crafter.yaml` | expectile 0.9, β 10 |

## Conflicts with PROMPT.md
- PROMPT.md forbids running git; Arnav asked for a commit and push after each phase, so that was done (no Claude attribution).

## Shared implementation choices
- **Configs:** plain YAML → frozen dataclasses with no defaults (a missing or unknown field is an error). Sweeps add
  `set` (overrides for every run) and zipped grid keys (`env_id,data_dir`). Results go to
  `results/runs/<config dir>/<sweep>/<run>`.
- **Packaging:** Poetry, Python 3.11.
- **One frozen-model interface** (docs/ARCHITECTURE.md) for RSSM, ensemble and TD-MPC2: the generic pipeline
  (`train/imagination.py`), the actor-critic, CEM/MPPI and the metrics only call it. The tabular model and the Sokoban
  text model have their own exact interfaces (a matrix model and a string model), documented in their modules.
- **d:** KL(π‖π₀) per state is `torch.distributions.kl_divergence`, which is exact for categorical and Gaussian
  policies. Trajectory KL = Σ_t over full episodes. d_imag weights imagined steps by the model's survival probability.
  d_real uses real episodes.
- **Gaussian policies** act in pre-tanh space; KL is invariant under the shared tanh bijection. π₀ smoothing for
  continuous actions is a minimum std (`pi0_eps`).
- **π is a deepcopy of π₀**, so d = 0 exactly at step 0. Planning with 0 iterations returns π₀ exactly, as does best-of-K with K = 1.
- **Model and π₀ cache:** keyed by the fields that determine them, shared across optimizer settings, guarded by a file
  lock. RNGs are reseeded after loading, so a run is identical whether or not the cache was hit.
- **Freeze checks:** `requires_grad_(False)` and parameter checksums (sha256 of raw bytes, any dtype) before and after
  policy optimization. Every evaluation asserts that the real-env step counter increased.

## FrozenLake (Task 1)
- **Terminal states:** the true model reads them from `env.unwrapped.P`. The learned model marks a state terminal iff
  the data contains a transition into it with `terminated=True`.
- **d visits are undiscounted** (trajectory KL), even when γ < 1; returns are discounted.
- **Horizon:** one `H` is both the optimized and the evaluated horizon (exact, from μ₀). H ≤ 100, the
  `FrozenLake-v1` time limit, which also applies on 8×8.
- **Fill rules:** "nearest" copies the seen action in the same state with the smallest cyclic index distance, and
  falls back to a self-loop. "optimistic" jumps to the goal with reward 1.
- **Data policy:** greedy w.r.t. value iteration on the true model (γ=0.99), ε=0.2 random.
- **Optimizer:** SGD on softmax logits initialised at log π₀, with the exact gradient from autograd. SGD rather than Adam, so the true-model return is monotone (sanity test 6).
- **Planning arm:** per-state best-of-K. Draw K actions from π₀(·|s) and take the one with the highest model Q
  (H-step optimal), with the closed-form selection probability. Rows are K = 1, 2, 4, … ≤ `steps`.
- **Reference lines:** π₀ = first row; ceiling = exact optimal return. IQL is not run (the exact optimum is tighter).
- **Real-env check:** the final policy's exact true return must match `mc_episodes` real rollouts within 5·max(SE, 1/n).

## Crafter (Task 2)
- **Offline data:** official JAX DreamerV3 run (own venv), converted by `scripts/convert_dreamer_replay.py`.
- **Budget N:** whole random episodes until exactly N steps (the last is truncated). Data quality is the same across N.
- **δ proxy (deviation):** Crafter cannot be reset to an imagined latent. δ is therefore the quantiles, over π's real
  states, of the mean-over-latents TV between prior and posterior.
- **imagined_return:** Σ_t w_t r̂ over imagined episodes from real first frames; w_t = model survival probability.
- **Ceiling:** the online DreamerV3 run's final score (read from its logdir). PPO from pixels would be a weaker
  ceiling. IQL (`configs/baselines/iql_crafter.yaml`) uses a CNN encoder.
- **wm_steps is fixed across N**, so small N trains more epochs. This is part of what the data scaling measures.
- **Deviations from DreamerV3:**
  - `nn.GRUCell` instead of the block GRU, and GroupNorm(1) in the CNN.
  - Zero initial state.
  - Adam instead of LaProp/AGC.
  - λ-returns bootstrap from the slow critic (EMA 0.98), and the critic is also regressed to the slow critic.
  - MSE image loss; REINFORCE actor with percentile-normalized advantages.
  - Model sizes from our own `SIZES` table (M is logged).

## MuJoCo (Task 3)
- **Data:** Minari `mujoco/{halfcheetah,hopper,walker2d}/medium-v0`, converted to the same flat format as Crafter
  (`scripts/convert_minari.py`). Each run uses N training steps plus `holdout` steps from disjoint episodes.
- **Equal-parameter comparison:** `params` is a target. Each architecture uses the smallest width (multiple of 8) that reaches it (`match_params`). M = actual count, excluding TD-MPC2's Q-target copy and obs probe.
- **Equal-error comparison:** every run logs `holdout_error`. This is the mean squared one-step prediction error in
  data-std units on held-out episodes, comparable across architectures. Matching is done in analysis
  (`analyze.py arch`: d* vs held-out error per architecture).
- **δ proxy (continuous, deviation):** true dynamics are deterministic, so TV to them is degenerate (1). δ is the
  per-step one-step error on π's real states:
  - ensemble: RMS normalized error of the mean prediction
  - TD-MPC2: RMS latent consistency error
  - RSSM: prior/posterior TV
- **Ensemble (PETS/MBPO):**
  - members share each batch, so diversity comes only from initialization (no bootstrap)
  - TS1 sampling; learned continue head (no hand-coded termination functions); no elites
  - MOPO u = max_i‖σ_i‖; disagreement = mean_i‖μ_i − μ̄‖ on imagined states
- **TD-MPC2:**
  - no policy prior (π is the shared imagination actor-critic); Q-targets are SARSA on dataset actions
  - SiLU instead of Mish
  - termination head on z′
  - obs probe trained on detached latents (does not shape z), giving obs-space error
  - MPPI uses the Q-ensemble mean as the terminal value
- **RSSM on vectors:** MLP encoder on symlog(obs); decoder predicts symlog(obs).
- **CEM/MPPI d:** the executed policy is the planner's first-step Gaussian N(μ, σ) (σ floored at π₀'s min std), so
  KL(N‖π₀(·|s)) is closed form. Rows = planner iterations (0 = π₀). Proposals start at π₀ along π₀'s mean imagined
  trajectory. CEM: temperature 0 (equal elite weights); MPPI: softmax(temperature·R).
- **IQL:**
  - one encoder trained by the Q loss; V and π read detached features
  - the AWR weight is capped at 100; the Q-target uses the online encoder
- **SAC:** standard (twin Q, auto-α). **PPO:** GAE treats truncation as termination.

## Sokoban (Task 4)
- **Environment:** own engine (`envs/sokoban.py`). gym-sokoban targets old gym, and we need to load arbitrary boards
  (true next state of an imagined board). Levels:
  - 6×6 including walls, 2 boxes
  - generated by reverse play, so they are always solvable
  - Boxoban rewards
- **Data policy:** optimal (BFS distance table per level) + ε=0.2 random, as in FrozenLake.
- **Text WM:** Qwen2.5-0.5B, fully fine-tuned (fp32 Adam), frozen in bf16. Prompt "Board/Action/Next", target "board,
  Reward, Done". Prompt and target are tokenized separately, so there are no merges across the boundary. Sampling at
  temperature 1 (the model's own distribution). Unparseable output ends the imagined trajectory with reward 0.
  `invalid_frac` is logged.
- **Policy:** an MLP on the one-hot board, over 4 game actions. **d is summed over game actions, not tokens.**
- **δ is exact:** the real env is deterministic, so TV = 1 − p_WM(true outcome text | board, action). This is measured on π's own imagined boards and is an upper bound on the next-board TV.
- **Best-of-K:**
  - per start level, K imagined trajectories of π₀; keep the best by imagined return
  - replay its action sequence in the real (deterministic) env from the same level
  - d = √(log K − (K−1)/K) (trajectory-level selection)
- **GRPO:** start boards sampled from the dataset (MBPO-style), G rollouts each, H steps. Population-std group
  normalization; PPO-clip; exact KL to π₀ per board.

## Mechanism ablations (Task 5)
- All run through the vector pipeline (ensemble, imagination AC), so only the environment property changes.
  - Sticky actions: Hopper.
  - Reward sparsity: CartPole, where reward 1 is paid only on reaching the time limit.
  - Terminal hazards: Hopper `terminate_when_unhealthy` on/off.
  - Contacts: Push-T friction (state observations).
- **Behavior data:** the unmodified env's SAC/PPO policy collects in every variant, with ε-random actions, so the
  behavior policy is the same across variants.

## Analysis (Task 6)
- **Fits:** both forms are linear in (α, β) and are fitted exactly by least squares through the origin. Peaks are closed form.
- **Cells:** a cell is a run name without `_seed=k`. CIs are percentile bootstraps over seeds.
- **Scaling:** a joint log-linear law in N, M, H (the factors that vary), fitted on non-held-out cells. Each held-out cell is reported with its prediction, its observation, its CI, and whether the prediction falls inside the CI.
- **Q3 onset:** the first d at which the imagined−true gap exceeds its d=0 value by ε. Predictors: √(ε/δ), H and 1/(1−γ), compared by Spearman ρ on log axes.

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
Check each of these first when you run.
- `configs/frozenlake/base.yaml` `lr` — tune so that true return peaks and then falls within `steps`.
- `scripts/slurm/array.sbatch`, `array_gpu.sbatch` — NYU partition/account lines.
- `src/wmx/envs/crafter.py` — `crafter.Env` signature, old-gym `step` API, `info["discount"]`.
- `scripts/convert_dreamer_replay.py` — DreamerV3 chunk names and keys. `scripts/run/crafter.sh` — DreamerV3 flags.
- `configs/crafter/base.yaml` `wm_steps`, `ac_steps`; `grid.yaml` — sizes span ~30× in logged M.
- `scripts/convert_minari.py` — Minari API and dataset ids. `pyproject.toml` — `minari[hf]` extra.
- `configs/mujoco/base.yaml` — env versions (v5), `wm_steps`, `ac_steps`.
- `src/wmx/envs/vector.py` — gym-pusht pymunk `space`; `configs/ablations/pusht.yaml` — env id and `obs_type`.
- `src/wmx/models/text_wm.py` — Qwen pad token; `configs/sokoban/base.yaml` — model id, `wm_steps`, `updates`.

## exploratory-study-0 (Phase 0): exact tabular pipeline (`configs/exploratory-study-0/`, docs/AUDIT.md)
Open decisions, each a `TODO(Arnav)` in `configs/tabular/base.yaml`:
- environment: `slip`, `step_cost`, `gamma`;
- data: `data_episode_len`, `behavior_route`, `behavior_eps`;
- reference: `reference` (fixed behaviour policy or behaviour cloning) and `pi0_eps`;
- model: `a0`, `reward_model`, `reward_prior`, `term_model`;
- KL convention: `kl_gamma`, `kl_H`;
- sweep: `n_seeds` and the N grid of `controls.yaml`.

`lr` is a VERIFY: check it with the debug sweep.

Implementation choices:
- Seeds: env / data / model / opt are children of `SeedSequence(seed)` unless set explicitly. The Dirichlet model and
  exact PG are deterministic, so only the data seed changes results today.
- The data policy is built on the true maze. It is part of the environment, not of training.
- With `known` reward or termination, the model receives the reward / terminal flag of the cell entered. That is
  true-environment information, by assumption. `learned` removes it (tested in `tests/test_exact.py`).
- In `learned` termination mode, terminal cells never seen in the data are non-terminal in the model, and their rows
  are the Dirichlet prior.
- The oracle optimises in the true model, so its "imagined" quantities are evaluated in the true model.
- μ₀ is known (the start cell).

## exploratory-study-0 and study E1–E6 (docs/STUDY.md)
Phase 0 is now **exploratory-study-0** (`configs/exploratory-study-0/`, which also records the learned-reward
configs that were run).

Decisions taken on 2026-11-29:
- reward known, termination learned;
- E4 uses the state-based reward (shared R);
- uniform Dirichlet prior, a0 ∈ {0.1, 1} in E3;
- E6 = 20 training + 10 held-out mazes.

Open decisions, each a `TODO(Arnav)`:
- `configs/study/base.yaml`:
  - `slip`, `gamma`, `plan_gamma`, `data_episode_len`;
  - `behavior_eps`, `ref_eps`, `a0`, `kl_gamma`;
  - FrozenLake's data and π₀ ε in `e1*.yaml` and `e3*.yaml`.
- Sweep files:
  - E2: N, injection locations and magnitudes;
  - E4: seeds;
  - E6: seeds, N grid, maze-family parameters, `kl_coef`.
- `configs/study/analysis.yaml`:
  - `decline_frac`, `inversion_frac`, `d_ref`, `fit_frac`;
  - `eps_grid` and the E6 split and metric.

VERIFY: `lr` (one value, and E4's per-h values). Check it with the debug sweeps.

Changed semantics:
- `wmx.exact.eps_obs` now uses the brief's definition, min(model rise, true drop). Previously it was the true drop
  given any model rise.

## MuJoCo / vector-task fixes (audit, 2026-11-26)
- **Parameter matching (`params_match: total`, default; `step` as a control).** `params_match: step` counts only what
  `model.step` uses to generate imagined rollouts (`STEP_MODULES`: ensemble all; RSSM img_in/gru/prior/reward/cont; TD-MPC2 dyn/rew/term). Matching
  total params gives TD-MPC2 ~10% dynamics (5 Q heads) and the RSSM ~35%, so total matching (the convention, and the
  default) is checked against `configs/mujoco/arch_stepmatch.yaml` (RSSM and TD-MPC2 re-sized by step params): if the
  architecture ranking holds under both, the matching choice does not drive it. Logged: `M` (the matched count),
  `M_step`, `M_total`.
- **Planning arms.** The proposal's planning test is Gao's best-of-n form, so that test uses the new best-of-n arm
  (`optimizer: bon`, `configs/mujoco/bon.yaml`): from each start state, `bon_pool` open-loop sequences of `bon_horizon`
  steps are sampled by running pi0 in the frozen model, scored by imagined return, and replayed in the real env from
  the same start; the imagined-best of each block of n is selected, so d = sqrt(log n - (n - 1)/n) exactly (no
  estimate). CEM keeps Arnav's iterations axis (`plan_axis: iters`, default) as a second planner. `plan_axis: alpha`
  (16 iterations, executed Gaussian moved a fraction alpha from pi0 toward the plan) is available for finer d near 0,
  but it blends toward one fixed plan rather than adding search, so it is not a test of the best-of-n form.
- **Comparable one-step error and delta (`probe_steps`).** A shared obs probe (models/probe.py, MLP 2x256) is fitted
  per run on the frozen model's deterministic one-step prediction (`model.predict`) -> normalized o_t. `holdout_error`
  and `delta_q*` now come from it (same units for every arch); the old values are `holdout_error_native` and
  `delta_native_q*`. Crafter (no probe) is unchanged.
- **Diverged imagination (`utils.guard_step`).** A non-finite imagined state/reward, or |s| > `STATE_BOUND` (ensemble:
  1e3 normalized units; RSSM and TD-MPC2 are bounded by construction), ends that rollout as a termination, in
  training (`imagine`), planning (`plan_return`) and evaluation. Logged: `imag_diverged` (fraction of imagined
  evaluation episodes ended this way).
- **Resume within a run.** The actor-critic saves actor, critic, slow critic, optimizers, return scale, rows and RNG
  states to `ac_state.pt` at every checkpoint and continues from there after a restart (removed on finish). Planning
  runs resume at row granularity from metrics.csv. Shared with Crafter.
- **BC on saturated actions (`bc_action_eps: 1e-3`).** BC fits atanh(clamp(a, +-(1 - eps))): an action at exactly +-1
  maps to 3.8 instead of 7.25 (eps 1e-6), so a few clipped actions cannot dominate a min-std-0.05 fit. Logged:
  `bc_saturated_frac`. SAC/IQL keep 1e-6.
- **IQL as in the paper (`normalize_reward`, `eval_deterministic`).** MuJoCo rewards x 1000 / (max - min complete-
  episode return in the budget); evaluation uses the mean (continuous) / mode (discrete) action. Crafter IQL keeps
  raw rewards (`iql_crafter.yaml`). Logged: `reward_scale`.
