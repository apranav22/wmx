# Study E1–E6: exact tabular experiments

All runs use `task: tabular` (`src/wmx/train/tabular.py`) through `scripts/sweep.py`. Configs are in `configs/study/`;
analysis and figures come from `scripts/study.py`, with settings in `configs/study/analysis.yaml`. Commands are in
docs/RUNNING.md §10. E7–E10 and the theory note (T1) are not built yet.

The exploratory study is kept as **exploratory-study-0**: `configs/exploratory-study-0/`,
`results/runs/exploratory-study-0/`, `results/analysis/exploratory-study-0/`.

## Decisions taken (2026-11-29)
1. **Reward and termination.** The reward is known; termination is learned (it is part of the transition model).
   Exploratory study 0 showed that a model given the true hazards is pessimistic on the two-route maze and is not
   exploited.
2. **E4 reward convention.** E4 uses the state-based reward (`reward_on: state`). Reward 1 is paid for each step
   spent in G; G and H are absorbing, and nothing is terminal. R(s,a) = r(s) is then exactly shared by the true and
   learned models, as the bound requires.
3. **Prior.** The Dirichlet prior is uniform over cells, with a0 ∈ {0.1, 1} as an E3 sensitivity check.
4. **E6 environments.** 20 training mazes (env_seed 0–19) and 10 held-out mazes (env_seed 1000–1009), all 12×12.

## Shared design (all experiments)
- **π₀ is fixed:** (1 − `ref_eps`)·π_route + `ref_eps`·uniform, built on the true maze with `plan_gamma`. It is the
  same for every N, p_B, γ and seed, and is never cloned from data.
- **Data policy:** the same construction with `behavior_*`. With `p_B` > 0, each episode follows the route-B policy
  with probability p_B.
- **Nested datasets.** `collect` draws its random numbers in a fixed per-step order. For one data seed, the
  N-dataset is therefore exactly the first N transitions of any larger one (tested). Bootstraps resample whole seeds,
  so this dependence across N is kept.
- **Independent seeds:** env, data, model and optimiser seeds are children of `SeedSequence(seed)`; the env seed is
  explicit for random mazes.
- **No true-environment information in training,** except by design:
  - the data and reference route policies;
  - with `known` settings, the reward functions and the terminal/absorbing cells with their self-loops.
  
  T itself is never used (tested).
- **Conditions:**
  - `oracle`: optimise in the true model;
  - `fixed`: π₀ only;
  - `learned`: optimise in the Dirichlet model;
  - `injected`: optimise in the true T plus a localized perturbation. This is an intervention, kept separate from
    estimation.
- **Optimisers:**
  - `pg`: exact policy gradient.
  - `pg_kl`: PG with penalty `kl_coef`·KL_model(π‖π₀).
  - `bok`: best-of-K over policies.
    - A candidate is a deterministic stationary policy with a(s) ~ π₀(·|s) independently in each state.
    - Its score is the exact model return; the executable policy is that one-hot policy.
    - Checkpoints are at K = 1, 2, 4, …; the selection is the first maximiser among the first K.
    - `bok_kl_analytic` = log K − (K−1)/K is the KL of the *selection distribution over candidates*. It is valid
      only when the scores have no ties: check `bok_ties` = 1.
    - It is not a trajectory KL. `d_true` and `d_model` give the exact trajectory KL of the selected policy.
- **Logged per checkpoint:** everything listed in docs/METRICS.md "Exact tabular", plus:
  - `gap_pos` / `gap_neg`: optimistic and pessimistic parts of the model-occupancy gap decomposition;
  - `route` and `mass_a` / `mass_b`: greedy route and true occupancy share on each route (labelled maps).
- **Logged per run:**
  - `tv_max_seen`, `tv_w_data`, `coverage`, `n_data_b`;
  - the true and model returns of π_A and π_B;
  - measured maze structure: `n_floor`, `shortest_path`, `bottlenecks`, `hazard_exposure`, densities.
- **Local arrays (E2).** With `save_local`, `local.npz` holds per checkpoint the true and model occupancy, the
  per-(s,a) gap contribution and the signed Bellman error e(s,a), plus the data counts and TV per (s,a).

## Run summary and statistics (`src/wmx/analysis/study.py`)
One optimisation run is one unit; checkpoints are never treated as independent observations.
- **Peak:**
  - The status is `identified` when the true return falls by ≥ `decline_frac`·(optimum − J_true(π₀)) after the peak.
  - It is `censored` when the peak is the last checkpoint.
  - Otherwise it is `unidentified`.
  - `d_peak` is reported only when identified. `d_peak_lower` keeps the censored lower bound.
- **Inversions:**
  - `eps_obs` = max over i<j of max(0, min(J_model[j] − J_model[i], J_true[i] − J_true[j])).
  - `pair_inv`: the share of all pairs where model and truth disagree.
  - `meaningful`: `eps_obs` ≥ `inversion_frac`·(optimum − J_true(π₀)).
- **Other run quantities:** `drawdown`, `max_gap`, `max_gap_increase` and `first_decline_step`.
- **`gap_dref`:** the gap at the first crossing of `d_ref`, interpolated between the two neighbouring checkpoints.
  It is nan if the run never reaches `d_ref`; it is never extrapolated. Reachability is reported as `dref_reached`.
- **Confidence intervals:** 95% percentile bootstrap over seeds. The same resample is used for every group, so
  paired and nested designs keep their dependence.

## Experiments

| Exp | Sweeps (debug / final) | Question | Outputs (results/analysis/study/EXP/) |
|---|---|---|---|
| E1 | `e1_debug` / `e1` | Reproduce exploitation: two-route and FrozenLake 8×8; N ∈ {500, 1k, 5k}; oracle vs learned | fig1–6; cells.csv; peak_status.csv |
| E2 | `e2_coverage[_debug]`, `e2_inject` | Mechanism: route-B coverage p_B at fixed N; local maps; error injection by location × magnitude × sign | fig1–8; coverage_runs.csv; maps.npz; inject_runs.csv |
| E3 | `e3_debug` / `e3` | Dataset-size scaling: 5 environments × a0 ∈ {0.1, 1} × N ∈ {500 … 100k}; predictive validation | fig1–10; cells.csv; fits.csv |
| E4 | `e4_debug` / `e4` | Horizon h ∈ {2 … 100} × N; bound B(h, δ), certification, alternative error measures | fig1–8, figA; measures_within_N.csv; slopes.csv; reeval.csv |
| E5 | (reuses E1, E3, E4) | Functional forms in d; within-run extrapolation; joint (d, N); limits of d | fig1–8; extrapolation.csv; joint.csv; path_dependence.csv; progress_measures.csv |
| E6 | `e6[_debug]`, `e6_opt[_debug]` | 20 training + 10 held-out mazes; transfer of the scaling; optimizer comparison | fig1–7; per_env_fits.csv; structure.csv; heldout_envs.csv; matched.csv |

### E3 predictive validation
Candidate forms in N:
- `const`;
- `log`;
- `power` (b N^−β);
- `power_c` (a N^−α + c, which also covers J∞ − c N^−η);
- `logistic` in log N (bounded);
- `broken` (continuous broken power law).

Procedure:
- **Fitting:** all forms are fitted to per-run values with N ≤ 10,000; one run is one point.
- **Selection:** the form with the smallest |mean error| at N = 20,000 is selected. That N is used for nothing else.
- **Prediction:** each form predicts N ∈ {50k, 100k}. Prediction intervals come from refits on seed-bootstrap
  resamples.
- **Reported per form:** absolute error, relative error, interval coverage and fit failures.
- **Guarantee:** held-out values cannot affect any fit or the selection (tested).
- **Data handling:**
  - Zeros and negative values are fitted in linear space, with nothing discarded.
  - `d_peak` uses identified peaks only, with the number of censored runs reported next to it.

### E4 notes
- **No paper in the repository.** The experiment is labelled *conditional on the formulation supplied in the
  brief*.
- **How certification is read:** a run is certified at ε when h ≤ H_safe(ε, δ_max). This reading must be checked
  against the paper. An uncertified model is not necessarily exploitable.
- **Settings and how each assumption is met:**
  - rewards ∈ [0, 1];
  - γ < 1;
  - shared R(s, a), through the state-based reward;
  - no terminal states (G and H are absorbing and known);
  - δ_max over all (s, a), including unvisited pairs.
- **Part A (`reeval`):** re-evaluates the saved policies at every γ without re-optimising.
- **Part D:** the alternative error measures are compared within each N, as empirical predictors only.
- **Part E:** log-log slopes against N of δ_max, max |gap| and ε_obs, per γ. The small-error expansion
  B ≈ h(h−1)δ predicts that the gap's slope follows δ's slope; that is an upper-bound argument, not an exponent
  for exploitation.

### E5 notes
- **Forms in d:**
  - `rl`: d(α − β log d);
  - `quad`: d(α − βd);
  - `sat`: A(1−e^{−ad}) − B(1−e^{−bd}), with A, a, B, b ≥ 0;
  - `msat`: A(1−e^{−ad});
  - `linear`;
  - `piecewise`: rise αd, then fall with slope β after d_b;
  - `const`: zero change.
  
  All except `const` pass through 0 at d = 0. Peaks come from a dense grid over the run's observed d range, so a
  form is never extrapolated beyond the observed d.
- **Within-run extrapolation:** fit on steps ≤ `fit_frac`·(last step), chosen before looking at the results; predict
  the rest. Checkpoints stay in chronological order.
- **Joint fits:**
  - The per-run α and β of `rl` are fitted against N as power laws on N ≤ 10k.
  - The predicted curve is compared with the observed mean curve at each held-out N.
- **Limits of d:**
  - share of steps where d decreases;
  - jumps in d and in J_true;
  - spread of J_true at similar d;
  - route switches;
  - the between-run dispersion of ΔJ_true at matched d_true, d_model, step and imagined gain.
- **Descriptive fitting, not a stopping rule.** Fits that use true returns describe or extrapolate a run. They are
  not deployable offline stopping rules; that is E10.

### E6 notes
- **Structure is measured, not controlled.** The generator controls size, wall and hazard density, S/G placement
  and the minimum S→G path length. Routes and bottlenecks are then *measured*, not controlled.
- **Transfer options for held-out mazes,** each predicting N ∈ {10k, 50k}:
  1. **Shared:** a power law fitted on all training mazes.
  2. **Env-specific:** fitted on the held-out maze's own runs with N ≤ 2,000.
  3. **Shared exponent:** the exponent from the training mazes, with a coefficient from the maze's own small-N runs.
  4. **Baseline:** the last observed small-N value.
  
  Held-out mazes never enter the choice of form.
- **Optimiser comparison:** the same maze, data, model and π₀ for every optimiser, compared at matched imagined
  improvement. The table also reports d and the budget (PG steps, or K).

## Workload (UNMEASURED: profile first)
Final run counts:

| Sweep | Runs |
|---|---|
| E1 | 360 |
| E2 coverage | 180 |
| E2 inject | 40 |
| E3 | 2,400 |
| E4 | 240 |
| E6 | 1,200 |
| E6 opt | 150 |
| **Total** | **≈ 4,570** |

Each PG run is 3,000 exact steps on S ≈ 60–110 states, plus exact evaluation of about 300 checkpoints. That suggests
seconds per run, and minutes to about an hour for everything on a 64-core CPU node. **This is a guess, not a
measurement.** Measure it with the debug sweeps (timings are in each run's `run.json`; docs/RUNNING.md §10) before
launching the finals. The E3 and E5 analyses refit forms with a bootstrap (`n_boot_fit`); lower it if the analysis is
slow.

## Deviations from the brief
- **E2 Part A:** route policies come from value iteration restricted to each route on the true maze (no slip
  assumed). Their exact returns are logged per run under the true model and the optimisation model.
- **E2 Part D:** perturbations move mass `inject_mag` to the reachable cell with the highest (or lowest)
  r + γV*_true. That defines sign and magnitude in value terms; the TV error of the change is at most `inject_mag`.
- **E3:** the "seeded random maze family" in E3 is three mazes (env_seed 0–2). E6 covers the family.
- **E6:** random finite MDPs (optional in the brief) are not built.
