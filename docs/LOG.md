# MuJoCo work log (branch `pranav/rebased` of namesarnav/wmx)

Dated record of what changed, why, and what the evidence was. Newest last. Settled design choices are also in
`docs/DECISIONS.md`; this file keeps the history, including what was tried and reverted.

## 2026-11-26: audit of the MuJoCo pipeline (base: upstream `4e4de91`)

Read the full Task 3 path (configs, vector trainer, the three world models, actor-critic, CEM, SAC/IQL baselines) and
ran its tests and the debug sweep on CPU with a synthetic dataset (Minari is not reachable from the audit machine).

Findings, and what was done about each:

| # | Finding | Change | Why |
|---|---|---|---|
| 1 | "Equal params" counted every parameter: TD-MPC2's dynamics got ~10% (its 5 Q heads took the rest), RSSM's ~35% | Added `params_match: total \| step` | First made `step` the default; **reverted to `total` (Arnav's) as default** at Pranav's call, with `configs/mujoco/arch_stepmatch.yaml` (8 runs) as a control: if the ranking holds under both, the choice doesn't drive it |
| 2 | CEM pressure axis (iterations 0, 1, 2, 4, 8, 16) jumps d from 0 to ~14 in one iteration | Added `plan_axis: alpha` (blend pi0 toward a 16-iteration plan) | Alpha gives fine d, but blending toward one plan is not more search, so it can't test the proposal's best-of-n claim. **CEM default reverted to `iters`**; the claim is tested by the new best-of-n arm (`optimizer: bon`, d = sqrt(log n - (n-1)/n) exactly) |
| 3 | Held-out error and delta measured differently per architecture (own decoder; three unrelated delta proxies) | Shared obs probe (`models/probe.py`); native values kept as `*_native` | Makes "matched by held-out error" and delta comparable across architectures. delta is still obs error on real states, not the proposal's TV on imagined states: the doc needs a sentence |
| 4 | IQL sampled actions at eval and used raw rewards | Mean action, reward x 1000/(max-min return), as in the IQL paper (MuJoCo only) | Stronger, standard reference line |
| 5 | No resume inside a run | Actor-critic saves state every checkpoint; planning resumes by row | Burst requeues/shutdowns would restart 300K-step runs from 0 |
| 6 | Ensemble imagined states could diverge to inf/NaN over 1000 steps | `guard_step`: a diverged rollout ends as a termination; `imag_diverged` logged | Keeps NaN out of losses, planning and evaluation |
| 7 | BC fit atanh of actions clipped at exactly +-1 (7.25 against min std 0.05) | `bc_action_eps: 1e-3` (atanh 3.8); `bc_saturated_frac` logged | Prevents a few saturated actions dominating BC. Real data later showed only 0.2-0.7% saturated, so this barely matters |

Also added the burst setup (`scripts/slurm/burst_gpu.sbatch` runs K jobs per A100; `burst_submit.sh`,
`burst_setup.sh`), `configs/mujoco/bench.yaml` (cost probe) and `arch_pilot.yaml` (12-run first pass sized to the
300 GPU-hour budget on Pranav's allocation, not shared with Crafter; corrected 2026-11-30).

## 2026-11-26: setting up on the servers

| Problem | Fix | Commit |
|---|---|---|
| Full install is 6.1 GB / ~40K files (3 GB NVIDIA libs, 1 GB triton, 1.1 GB CUDA torch); crunchy has no GPU and Pranav's home quota is 500 MB | `scripts/run/crunchy_setup.sh`: CPU torch, no caches (~2.2 GB measured on crunchy) | `05b0dba` |
| uv wrote its Python and cache into `$HOME` on burst | `UV_PYTHON_INSTALL_DIR` on /scratch, `UV_NO_CACHE=1` | `05b0dba` |
| Minari downloaded the datasets but could not read them (`h5py` missing; this was a `# VERIFY` line) | `minari[hf,hdf5]` in `pyproject.toml` | `67935be` |
| Burst setup would have pulled into the Dreamer checkout at `/scratch/$USER/wmx` | MuJoCo uses `/scratch/$USER/wmx-mujoco` + its own venv | `4e2afe6` |
| CPU debug sweep stalled on a burst Jupyter node: threads were split over `os.cpu_count()` (whole machine), not the job's cores | `os.sched_getaffinity` / `nproc` | `b378d6c` |

Crunchy (crunchy1): setup passed, data converted (HalfCheetah/Hopper/Walker2d medium, ~1M steps each), debug sweep
9/9 done on real data with d = 0 at row 0 and no divergence. SAC (9 runs) then IQL (18 runs) started there.
`/scratch` on crunchy is the machine's local disk, not under the account quota (`quota -s` shows only the 500 MB home);
it is shared by all users of that machine and not backed up.

## 2026-11-26: burst bench (job 44214, 1x A100, 3 runs side by side)

HalfCheetah, N = 100K, 2M params, 20K actor-critic steps. Cost **4.46 GPU-hours** (04:27:46).

| | World model + pi0 + probe | Policy (20K steps) | pi0 true return (d=0) | pi0 imagined (d=0) | d_real at step 5K |
|---|---|---|---|---|---|
| Ensemble | 37 min | 37 min | 783 | 1,960 | 51 |
| RSSM | 2 h 4 min | 32 min | -87 | 11,002 | 37 |
| TD-MPC2 | 4 h 15 min | 13 min | 27 | 12,299 | 208 |

Held-out error (shared probe): ensemble 0.010, RSSM 0.020, TD-MPC2 0.041. No diverged rollouts.

Two problems, so no further GPU runs until fixed:
1. **Checkpoints too sparse.** True return has already collapsed by the first checkpoint (step 5K), at d 37-208
   (per-step KL 1.4-43 nats). The peak, if any, is in the first few hundred steps, so 300K steps is wasted.
   Planned fix: log-spaced checkpoints early (0, 50, 100, 200, 400, ...), possibly a lower actor learning rate.
2. **pi0 is far below the data** (data episodes average 11,620). See the diagnostic below.

## 2026-11-26: pi0 diagnostic (`scripts/diag_pi0.py`, commit `90e50fa`)

Loads the cached bench models (no retraining) and checks the data, pi0 and the model.

| | pi0 std (pre-tanh) | pi0 real, sampled | pi0 real, mean action | Reward head on real data (pred / true) | Imagined reward/step under pi0 |
|---|---|---|---|---|---|
| Ensemble | 0.54 | 927 | 9,430 | 11.79 / 11.82 | ~2 |
| RSSM | 0.58 | -64 | -484 | 11.76 / 11.82 | ~12 |
| TD-MPC2 | 0.54 | 514 | 791 | 11.85 / 11.82 | ~14 |

Reading:
- Reward heads are accurate, so reward bias is ruled out.
- **pi0's spread is too large.** The ensemble's mean action nearly matches the data (9,430 vs 11,620) but sampling
  from pi0 scores 927, and every curve's d = 0 point uses sampled actions. The behaviour policy evidently had far less
  noise, so BC overestimates the spread; 20K BC steps may be too few.
- **RSSM's pi0 fails even with mean actions.** Suspected cause: BC trains on 16-step windows that restart the RSSM's
  memory, while the real env runs it for 1,000 steps. TD-MPC2 has no memory, so its weak mean-action return (791) has
  another cause, probably its latent dropping what pi0 needs.
- **RSSM and TD-MPC2 imagine data-like rewards whatever pi0 does** (~12-14 per step vs ~0-0.5 real). That is real
  model error, but it puts their curves ~11,000 apart before any optimization. The ensemble roughly tracks reality.

Next (CPU, before any more GPU time):
1. Retrain only pi0 (frozen world model) for longer, e.g. 100K steps: does its spread shrink and its sampled return
   approach the data? If yes, raise `bc_steps`; if not, capping pi0's spread changes the reference policy: Pranav's
   decision (he owns the MuJoCo experiment); tell Arnav, since Crafter uses the same pi0 recipe and d* is compared
   across tasks.
2. Reset the RSSM's memory every 16 steps in pi0's real-env evaluation: if its return jumps, train BC on longer windows.

## 2026-11-26: pi0 BC-length test (`scripts/diag_bc.py`)

Next step 1 above, as a script: trains a fresh pi0 on a bench run's cached, frozen world model with the run's exact
BC objective, and reports spread, train / held-out BC loss, and real return (sampled and mean action) at 20K, 50K and
100K steps. Writes nothing to the run or the model cache. Result: pending (Pranav running it).

## 2026-11-27: dense early checkpoints (`early_checkpoints`)

The bench's true return had collapsed by the first checkpoint (step 5,000, d 37-208), so any peak was skipped. New
config field `early_checkpoints` (vector tasks): extra actor-critic checkpoints before the regular `every` spacing.
Default `[25, 50, 100, 200, 400, 800, 1600, 3200]`, then every 5,000 as before; resume handles them like any other
checkpoint. Crafter is unchanged. Cost: 8 more evaluations per run (10 real episodes + 64 imagined each).

Ownership: Pranav owns the MuJoCo experiment, so its design choices (pi0 recipe, checkpoints, sizing) are his; Arnav
is informed of anything that changes cross-task comparisons.

## 2026-11-27: overnight bench re-run with early checkpoints (`configs/mujoco/bench_early.yaml`)

Same cells as the bench (same cache keys, so the cached world models and pi0 load; only the 20K-step actor-critic
phase reruns), with the new early checkpoints. Question: does true return rise and peak before it collapses? Caveat:
pi0 is still the noisy one (sampled actions score 927 vs 9,430 for its mean on the ensemble), so an early rise could
partly be the policy shedding pi0's noise rather than a genuine gain. Result: pending.

## 2026-11-29: home is now `pranav/rebased` on namesarnav/wmx

The work started on Pranav's fork (apranav22/wmx, branch `mujoco-fixes`) and was moved to namesarnav/wmx as
`pranav/rebased`, together with the FrozenLake and Crafter-Dreamer branches. That branch is now rebased onto main
`667a354` (tabular study E1-E6, exploratory-study-0); the rebase was clean. `burst_setup.sh` clones from it. Existing
checkouts on crunchy and burst need their remote and branch switched. The fork's `mujoco-fixes` is superseded.

## 2026-11-30: SAC and IQL reference lines (crunchy, all 27 runs done)

Mean over 3 seeds of the final and best evaluation return:

| Env | SAC final / best (1M real steps) | IQL N=100K final / best | IQL N=900K final / best |
|---|---|---|---|
| HalfCheetah-v5 | 10,232 / 10,232 | 6,320 / 9,325 | 13,495 / 15,157 |
| Hopper-v5 | 1,401 / 3,176 | 3,489 / 3,605 | 3,566 / 3,621 |
| Walker2d-v5 | 4,151 / 5,065 | 6,084 / 6,210 | 6,092 / 6,233 |

- **SAC is not a ceiling here.** It is below IQL in every environment; the Minari medium data (HalfCheetah episodes
  average 11,620, max 13,924) comes from policies trained longer than 1M steps.
- **Use best, not final, for reference lines.** SAC Hopper collapses late (3,176 -> 1,401); IQL HalfCheetah at N=100K
  drops from 9,325 to 6,320.
- For scale: pi0's mean action on the ensemble model (HalfCheetah, N=100K) scored 9,430, about IQL's best at that N.

Open decision (Pranav): the ceiling line. Options: best of SAC-best / IQL-best / best data episode per environment
(free); SAC for longer, e.g. 3M steps; or two plain reference lines without a "ceiling" label.

## 2026-11-30: longer BC does not fix pi0 (`diag_bc.py`, job 44449)

Fresh pi0 on the bench's frozen HalfCheetah models (N = 100K), 5 real episodes per point:

| Model | BC steps | Spread | Held-out NLL | Sampled return | Mean-action return |
|---|---|---|---|---|---|
| Ensemble | 20K / 50K / 100K | 0.55 / 0.53 / 0.52 | 4.19 / 3.96 / 3.94 | -194 / 1,156 / 2,238 | 1,253 / 3,597 / 8,929 |
| TD-MPC2 | 20K / 50K / 100K | 0.55 / 0.52 / 0.49 | 4.50 / 5.05 / 8.26 | -251 / 229 / 3 | 691 / 2,791 / 3,582 |

RSSM crashed: the bench's saved configs predate `early_checkpoints` (fixed: the diag scripts now fill newer fields
from base.yaml).

- **The spread stays ~0.5 however long BC runs,** so sampled pi0 stays far below the data (2,238 vs 11,620). The
  ensemble's held-out loss levels off after 50K (starting to overfit); TD-MPC2's worsens sharply (BC on its latents
  overfits). With 100 training episodes, BC cannot recover how precise the data's policy was.
- **BC runs vary a lot:** a fresh pi0 at 20K scored 1,253 with its mean action, the cached one 9,430; standard errors
  reach +-3,400 over 5 episodes.
- **So the fix is to narrow pi0, not to train it longer.** Options (Pranav's decision): cap `max_std` (e.g. 0.2);
  evaluate pi0 at a lower temperature (same effect on d, explicit); or keep the wide pi0 and accept that early true
  gains include the policy shedding noise.

## 2026-11-30: pi0 temperature (decision: sharpen pi0 by a temperature, not cap `max_std`)

Pranav chose a temperature over capping `max_std` or keeping the wide pi0: it keeps BC's best-fit mean, needs no
retraining (`max_std` is part of the world-model cache key; the temperature is applied after the cache), and makes
the sharpening one explicit, reported number.

- `GaussianActor.temperature` (plain attribute, default 1): std is multiplied by it. Not a parameter, so it leaves
  checksums and cached models unchanged; the optimized policy, deep-copied from pi0, keeps the same scale.
- `pi0_temperature` (VectorConfig; base.yaml 1.0 until chosen, `TODO(Pranav)`), set after `load_or_train`; logged per
  row. Continuous actors only.
- `scripts/diag_temperature.py` picks it per environment on CPU: fits pi0 with the run's recipe (ensemble input =
  normalized observations, so no world model is trained), over several BC seeds, and reports sampled return at
  several temperatures against the mean action and the data. Suggests the largest temperature reaching 90% of the
  mean-action return. Not yet run.

## 2026-11-30: bench_early result, and early checkpoints now count from `critic_warmup`

Job 44467 (0.75 GPU-h). Every checkpoint at steps 0-800 has d_real = 0: the actor is frozen for the first
`critic_warmup` = 1000 steps, so those rows are all pi0 and their spread is evaluation noise (ensemble true return
487-1132 at d = 0). By step 1600 (d 9-40) true return is already at or below pi0 for all three models. The window where a
rise could happen, steps 1000-1600, had no checkpoints, so the question is still open.

Fix: `early_checkpoints` are now offsets from `critic_warmup` (base.yaml: [0, 25, ..., 3200] -> steps 1000-4200).
Re-run bench_early once `pi0_temperature` is set, so the re-run also uses the sharper pi0 (one run, ~0.75 GPU-h).

## 2026-11-30: pi0 temperature per environment (`diag_temperature.py`, job 47803)

HalfCheetah: tau 1.0 gives 685 (10% of the mean-action return 7102), 0.15 gives 7229 (102%) -> **0.15, provisional**. Large spread
across BC seeds (+-5.5K on the mean action: one BC seed fits badly); the bench's pi0 is a good fit (mean action 9430).
Hopper: tau 1.0 already gives 91% (3246 vs 3575, above the data's 2906) -> **1.0**. Walker2d: tau 1.0 gives 73% (4438 vs 6075); 0.4 gives 93%, 0.25 gives 100% with a much smaller spread across BC seeds (+-93 vs +-595) -> **0.4, provisional** (largest tau above 90%; 0.25 if the seed spread matters more).
Note: a smaller tau makes pi0 narrower, so the same change in the policy gives a larger d. d values are comparable
within an environment, not across environments with different tau. `configs/mujoco/bench_temp.yaml` re-runs the
HalfCheetah bench with tau 0.15 and the corrected early checkpoints.
Why 0.15 is provisional: (1) it is the smallest value tested, the only one above 90%, and nothing between 0.25 and 0.15
or below was tried; (2) 3 BC seeds x 5 episodes, +-5.7K across seeds, so 60% vs 102% is partly noise; (3) the test fit
fresh pi0s, not the bench's pi0 the runs use. Check: `diag_pi0.py <bench run> --episodes 10 --temperatures ...` on the
bench's own pi0. Also: `entropy` 3e-4 rewards a wider policy, so from a narrow pi0 some of d may be the std growing back,
not exploitation; compare d with the policy std in metrics before reading the curve.

## 2026-11-30: tau on the bench's own pi0 (`diag_pi0.py --temperatures`, job 47813) -> HalfCheetah 0.2

Ensemble bench pi0, 10 episodes: mean action 5994 +- 1229, full noise 901. Sampled return by tau: 0.4 3652, 0.3 2371,
0.2 6067, 0.15 8912, 0.1 5594 (SE ~900-1400 each). Everything at tau <= 0.2 is at mean-action level within noise; 0.4
and 0.3 are not (the dip at 0.3 is noise or a gait that sometimes fails). Chose **0.2**: the largest tau that reaches
the mean-action return (same rule as diag_temperature.py), so pi0 stays as wide as possible, which also limits d
growing from the entropy bonus widening the policy back out. 0.15 scored higher but within ~2 SE. `bench_temp.yaml`
now uses 0.2. Both tests agree that tau <= 0.2 fixes HalfCheetah's pi0.

## Open TODO

- [ ] **RSSM memory-reset test** (pi0 diagnostic, next step 2). RSSM's pi0 scores -484 with mean actions while the
  ensemble's scores 9,430. Hypothesis: BC trains on 16-step windows whose RSSM memory starts from a reset, but in the
  real env the RSSM filters for 1,000 steps, so pi0 sees memory states it never trained on. Test: in pi0's real-env
  evaluation, reset the RSSM state every `seq_len` (16) steps; if the return jumps, train BC (and the probe / actor
  start states) on longer windows. Not yet written.
- [x] Denser early checkpoints: `early_checkpoints` (2026-11-27).
- [ ] Maybe a lower actor learning rate, decided after a run with the early checkpoints.
- [ ] Choose the ceiling line (see 2026-11-30 SAC/IQL entry).
- [x] Choose how to narrow pi0: temperature (2026-11-30).
- [ ] Run `diag_temperature.py`, set `pi0_temperature` per environment; re-run diag_bc for RSSM.
- [ ] Tell Arnav the three design decisions (sizing control, best-of-n for the planning claim, shared probe + a
  sentence in the proposal on how delta is measured), then the PR.
