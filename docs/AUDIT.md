# Repository audit (Phase 0)

## What exists

| Part | Where | Notes |
|---|---|---|
| Environments | `envs/frozenlake.py` (gym, true model from `P`), `envs/maze.py` (text / random maps, slip p), `envs/crafter.py`, `envs/sokoban.py`, `envs/vector.py` (MuJoCo, CartPole, Push-T) | maze family is fully known: exact T, R, termination |
| Offline data | `frozenlake.collect` (optimal + `data_eps` random), `maze.collect` (behaviour policy), Minari / Dreamer / Sokoban converters | `maze.collect` now returns (s, a, r, s', done) |
| World models | `models/tabular.count_model` (MLE + fill rules for unseen (s,a)), `exact.dirichlet_model`, ensemble / RSSM / TD-MPC2 / Qwen text model | |
| Optimisers | exact PG: `policies/tabular.exact_pg` (finite H) and `exact.policy_gradient` (discounted, linear solve); best-of-K per state (`policies/tabular.best_of_k`) and over open-loop sequences (`exact.sample_sequences`); imagination actor-critic; GRPO; CEM/MPPI; MOPO | |
| Reference π₀ | FrozenLake: behaviour cloning, `pi0_eps` = 1e-3; presentation: fixed (1−ε)·π_route + ε·uniform; neural tasks: BC | |
| Return, KL | `metrics.evaluate` (finite-H forward recursion, undiscounted visits), `exact.value/visits` (linear solve), `kl_d`, `d_from_kl` (Monte-Carlo), `best_of_k_kl` | |
| Configs, runs | frozen dataclasses (`config.py`), `scripts/sweep.py` (grid, seeds, `done` resume, workers, SLURM), `results/runs/<task>/<sweep>/<run>/` | |
| Analysis | `analysis/summary.py`, `analysis/fits.py`, `scripts/analyze.py`, `scripts/presentation.py` | |
| Tests | `test_tabular`, `test_sanity`, `test_presentation`, `test_analysis`, task tests | |

## Measurement problems and confounds found

1. **FrozenLake π₀ depends on N.** π₀ is cloned from each dataset, so changing N changes both the model and the
   reference policy; d* across N mixes the two. Phase 0 offers `reference: behavior` (one fixed π₀) or `bc`.
2. **FrozenLake d is dominated by smoothing.** With `pi0_eps` = 1e-3, one state's KL can reach log(A/1e-3) ≈ 8.3 nats,
   so d mostly counts how many visited states moved away from a near-deterministic π₀.
3. **One seed drives everything.** FrozenLake and the presentation runner draw data and optimisation from one RNG;
   data noise and optimiser noise cannot be separated. Phase 0 spawns independent env / data / model / opt seeds.
4. **Two KL conventions coexist.** FrozenLake: undiscounted trajectory KL with the 100-step limit (γ = 1, so it is
   consistent there). Presentation: discounted occupancy-weighted KL. Phase 0 makes it explicit: `kl_gamma`, `kl_H`
   (definition in docs/METRICS.md).
5. **True reward and termination enter the presentation model.** Only T is learned; R and terminal cells come from the
   true maze. It is a modelling assumption, now a config choice (`reward_model`, `term_model`), so the leak-free
   setting can be tested.
6. **Unseen (s,a) in FrozenLake are filled by hand-chosen rules** (`fill`); the fill rule largely decides what can be
   exploited. The Dirichlet prior (`a0`) is the Phase 0 alternative.
7. **Per-state best-of-K is not the analytic best-of-K.** log K − (K−1)/K holds for one selection over K samples,
   not for an independent selection in every visited state.
8. **δ is weighted by imagined visits only** (FrozenLake). Phase 0 logs TV weighted by both true and model occupancy.
9. **The presentation runner** writes one CSV per experiment, has no per-run resume and saves no checkpoints.
10. Checked and fine: FrozenLake uses the true model only for the data policy, the ceiling and the end-of-run
    Monte-Carlo check, never during optimisation. Analysis picks the peak with the true return, which is evaluation,
    not model selection.

## Phase 0 plan (implemented)

- `src/wmx/exact.py`: added P_π / r_π (`policy_mdp`), `values`, `arrivals`, finite-H `visits`, `occupancy`, `tv`,
  `gap_terms` (exact return-gap decomposition), `optimal_policy`.
- `src/wmx/train/tabular.py` (`task: tabular`): data → frozen model → oracle / fixed / learned → checkpoints →
  independent exact evaluation, with integrity checks. It runs through `scripts/sweep.py`.
- `configs/tabular/{base,debug,controls}.yaml`; `scripts/tabular_report.py analyze|plot`; `scripts/run/tabular.sh`.
- `tests/test_exact.py`: the 11 mathematical checks plus seeds, leakage, controls and resume.
- Kept unchanged: the FrozenLake, neural and presentation pipelines (the presentation runner only adapts to the new
  `collect` output).
