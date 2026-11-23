# Experiments

Every experiment has one sweep file and one command. `scripts/run/<task>.sh` wraps them all (see docs/RUNNING.md).
Results land in `results/runs/<config dir>/<sweep>/<run>/metrics.csv`, and analysis output in `results/analysis/...`.

**Bug signals for every curve experiment** (CONTEXT.md §8). These are bugs, not findings:
- True return never falls. There is nothing to exploit: check the fill rule or data coverage.
- True return falls from d = 0. The optimizer, π₀ or evaluation is broken.
- Imagined ≠ true return with the true model (tests `test_sanity.py::test_2`, `test_sokoban.py`).
- d is infinite or jumps. π₀ smoothing is missing.

## FrozenLake (Task 1)
| Experiment | Question | Sweep | Command | Expected |
|---|---|---|---|---|
| N sweep | Q1, Q2 | `configs/frozenlake/n_sweep.yaml` (10 N × 30 seeds) | `scripts/run/frozenlake.sh n_sweep` | imagined return rises past the optimum; true return peaks at d* (≈0.21 at N=2K, 0.28 at N=10K) then falls; d* and peak grow with N |
| Fill-rule ablation | which unseen-(s,a) rule drives exploitation | `fill_ablation.yaml` (4 rules × 4 N × 30) | `… fill_ablation` | optimistic exploits most (large gap, small d*); self/uniform least |
| Safe horizon | Q3 | `safe_horizon.yaml` (3 N × 5 H × 5 γ × 10) | `… safe_horizon` | onset tracks √(ε/δ) better than H or 1/(1−γ) |
| Planning arm | Q1 (d² form) | `planning.yaml` (best-of-K, K ≤ 2^20) | `… planning` | the d(α−βd) form fits better than d(α−β log d) |

## Crafter (Task 2)
| Experiment | Question | Sweep | Command | Expected |
|---|---|---|---|---|
| Online DreamerV3 | offline data | — | `scripts/run/crafter.sh dreamer` | ≥ 1M steps in `data/crafter` |
| Pilot | gate | `configs/crafter/pilot.yaml` | `… pilot`, then `… gate` | **PASS rule (set in advance):** in both seeds, imagined return rises with d; true return peaks mid-run, then falls ≥ 20% and by more than 2 SE |
| Main grid | Q1, Q2 (held-out N=1M, size l) | `grid.yaml` (4 N × 4 sizes × 3 H × 5) | `… grid` | d* and peak scale smoothly in N and M; held-out cells are predicted within CI |
| IQL | reference line | `configs/baselines/iql_crafter.yaml` | `… iql` | below the peak of the imagination runs |

## MuJoCo (Task 3)
| Experiment | Question | Sweep | Command | Expected |
|---|---|---|---|---|
| Architectures | Q2 (architecture); equal-params and equal-error comparisons | `configs/mujoco/arch.yaml` (3 envs × 3 archs × 2 N × 2 sizes × 3) | `scripts/run/mujoco.sh arch` | at equal params the archs differ in d*; at equal held-out error the differences shrink if one-step error is what matters |
| RL vs CEM | Q1 | `cem.yaml` (ensemble; rows = CEM iterations) + arch's ensemble runs | `… cem` | CEM fits d(α−βd); AC fits d(α−β log d) |
| MOPO λ | do α, β change or only d*? | `mopo.yaml` (λ ∈ 0…3) | `… mopo` | larger λ shifts d* right; check whether β changes |
| Ceilings / IQL | reference lines | `configs/baselines/sac_mujoco.yaml`, `iql_mujoco.yaml` | `… sac`, `… iql` | SAC ≫ IQL ≈ medium data |

## Sokoban (Task 4)
| Experiment | Question | Sweep | Command | Expected |
|---|---|---|---|---|
| Best-of-K | Q1 (closed-form d) | `configs/sokoban/bok.yaml` (K = 1…128) | `scripts/run/sokoban.sh bok` | true return rises then falls with K; d(α−βd) fits |
| GRPO | Q1 (d log d) | `grpo.yaml` (kl_coef ∈ {0, 0.01, 0.1}) | `… grpo` | with kl_coef = 0, d grows without bound and true return peaks then falls. A larger kl_coef caps d |

d is over game actions. δ is exact (1 − p_WM(true outcome)). `invalid_frac` tracks unparseable model outputs.

## Mechanism ablations (Task 5, Q4)
| Property | Sweep | Command | Compare |
|---|---|---|---|
| action stochasticity | `configs/ablations/sticky.yaml` (Hopper, ς ∈ 0…0.5) | `scripts/run/ablations.sh sticky` | d*, β vs ς = 0 |
| reward sparsity | `cartpole.yaml` (dense vs sparse) | `… cartpole` | d*, β sparse vs dense |
| terminal hazards | `termination.yaml` (Hopper termination on/off) | `… termination` | d*, β with vs without |
| contact discontinuities | `pusht.yaml` (friction default, 0.2, 1, 3) | `… pusht` | d*, β vs default |

Before these, run `… policies` (behavior policies and ceilings) and then `… data` (one dataset per variant).

## Analysis (Task 6)
`scripts/run/analysis.sh all`. Each command writes a CSV and a PNG under `results/analysis/`:

| Command | Output |
|---|---|
| `q1` | per-run fits of both forms, with R²; curves vs d with π₀/IQL/ceiling lines |
| `q2` | cell estimates with CIs; joint scaling law; held-out extrapolation error |
| `q3` | safe-horizon scatter |
| `q4` | d*, β per variant |
| `disagreement` | disagreement onset vs d* |
| `mopo` | α, β, d*, peak vs λ |
| `arch` | equal-params bars and equal-error scatter |

# Experiments: overall shape

The map of the project. Details and dated entries are in `EXPERIMENT_LOG.md`; rules are in `DECISIONS.md`.
Last updated 2026-11-22.

## Questions (proposal §2)
1. **Form.** Does true return vs d follow d(α − β log d) for RL and d(α − βd) for planning?
2. **Scaling.** How do d\*, peak true return and the imagined–true gap scale with data N, model size and horizon H?
   Do the laws extrapolate to held-out settings?
3. **Safe horizon.** Does exploitation start where √(ε/δ) predicts?
4. **Mechanisms.** Which environment properties move d\* and β?

## Settings
| # | Setting | Role | Owner | Compute | Status |
|---|---|---|---|---|---|
| 1 | FrozenLake (tabular) | method validation; report appendix | Pranav, Arnav | crunchy1 CPU | stage A running, stage B queued |
| 2 | **Crafter** (DreamerV3) | **talk**; main scaling result | Pranav (proposed) | burst A100 | code backed up; not ported |
| 3 | MuJoCo (ensemble / RSSM / TD-MPC2) | architecture comparison | — | — | not started; not in talk |
| 4 | **Sokoban** (Qwen text WM, best-of-K, GRPO) | **talk**; both Gao forms | Arnav (proposed) | burst A100 | not started |
| 5a–d | Mechanisms: sticky actions, sparse cartpole, Hopper termination, Push-T | Q4 | — | — | not started; not in talk |

Budget: 300 GPU-h on NYU cloud bursting (any GPU type counts the same, so use A100s), for Crafter + Sokoban.
FrozenLake uses none. Machines: crunchy1 (CPU), burst, Mac.

**Burst** (course email): OOD only, https://ood.burst.hpc.nyu.edu/ (VPN off campus), no SSH. Account
`csci_ga_3033_125-2026fa`. A100: `c12m85-a100-1` (12 CPU, 85 GB, 1× A100 40 GB). Setup on `interactive` /
`n2c48m24` (CPU). **GPU instances idle for 20 min are shut down**: GPU jobs must stay busy and be resumable.

## 1. FrozenLake
```
Exp 0 / 0b (8x8, our pipeline)    done   exploitation at small N; d* ∝ N^0.10 fails held-out test; gain passes
Exp 1b (same error, placement)    done   error on the optimal path hurts ~3x more; placement sets severity, not onset
Stage A pilots (8x8/12x12/16x16)  8x8, 12x12 done; 16x16 running   8 N x 5 seeds: locate the band
Stage B scaling (every map with a band >= 3 cells)  queued, auto-starts   12 N x 30 seeds per map + held-out test
```
**Shape so far (stage A).**
- **Exploitation lives in a band of N about one decade wide.**
  - Below the band: no reward in the data, so nothing to exploit.
  - Above it: the model is exact where the policy goes, so the policy converges to the optimum.
  - Where it sits: 8x8 300–3K, 12x12 1K–10K. Bigger maps move it up.
- **d\* is bounded** by the converged distance d_conv ≈ d(π\*, π₀): 3.24 on 8x8, 4.4 on 12x12.
  - 8x8: d\* is flat inside the band (≈ 0.6 d_conv).
  - 12x12: d\* rises 2.75 → 3.14 → 4.20 (ρ 0.59, p 0.02, 5 seeds), i.e. 0.62 → 0.71 → 0.95 d_conv. It climbs toward
    the bound, so part of the rise may be the cap rather than a law.
  - Both maps start their band at d\* ≈ 0.6 d_conv. One observation, worth checking on 16x16.
- **Peak true return and gain rise cleanly with N** on every map.

**Planned analysis (data already in hand).**
- d\* as a fraction of d(π\*, π₀).
- Whether the three maps' bands collapse onto δ or N/S.
- A continuous drop size and imagined–true gap alongside the binary "exploited" label.

**Caveat.** π₀ is cloned from the same N, so the d ruler shifts with N.

## 2. Crafter
Protocol (`scaling-wms` `experiments/dreamer/`, to be ported):
1. One online Dreamer run collects ≥ 1.05M steps.
2. Nested subsets (50K–1M); train a world model on each, then freeze it.
3. π₀ is behavior-cloned on the same subset.
4. An actor-critic trains in imagination.
5. At each checkpoint: J, Ĵ, d, δ.

| Tier | Runs | Output |
|---|---|---|
| 1 | 50K, size S, H 15, 3 seeds | J and Ĵ vs d; imagined vs real rollout video |
| 2 | 4 N × 1 size × 1 H × 3 seeds | d\* vs N, held-out N (the talk's scaling claim) |
| 3 | + size or H | report only |

Before spending A100 hours:
- Check the smallest budget's data has reward or achievements.
- Optimize until Ĵ plateaus.
- Decide the π₀ source.
- Use real-env Dreamer as the ceiling.

## 4. Sokoban
Arnav's Phase 4. Design not yet written down here.

## Where things are
| What | Where |
|---|---|
| Stage A / B runs | crunchy1 `/scratch/pa2896/wmx-runs/results/runs/{pilot,scaling}_*` |
| Stage A / B status, logs, reports | crunchy1 `/scratch/pa2896/stage{A,B}/` (`status`, `logs/`, `reports/`, `decision.md`) |
| Dreamer code (backup) | `~/Documents/rlfm/scaling-wms` branch `dreamer-crafter`; crunchy1 `/scratch/pa2896/backup/` |
