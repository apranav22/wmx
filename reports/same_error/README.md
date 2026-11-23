# Experiment 1b: Same model error, different placement

**Date:** 2026-10-22
**Script:** `experiments/same_error.py` (reuses the pipeline in `experiments/frozenLake.py`; ported from the old scaling-wms repo, branch same-error-experiment @ 0e88708)
**Environment:** FrozenLake 8×8, standard slippery dynamics, γ = 0.99
**Runs:** 4 error sizes × 3 placements × 20 seeds = 240, plus an η = 0 control

![results](same_error.png)

## Hypothesis

The safe-horizon theory (Bhamidipaty et al., 2026) summarizes model quality with one
number, δ: the worst-case one-step total-variation (TV) error. We test whether δ is
enough to predict exploitation.

**Claim:** at identical δ, how badly a policy exploits the model depends on *where*
the error sits. Error in states the policy visits, in directions that overstate value,
should matter far more than the same amount of error elsewhere.

**Prediction:** at equal δ, errors on the optimal path cause earlier and deeper
collapse than uniformly placed errors, and errors in unvisited states cause little or
none. A value-weighted error measure should predict collapse better than raw TV error.

## Setup

1. **Model = true table + injected error.** No model is learned from data, so the
   error is known exactly.
2. **Exact error size.** For each of K = 8 chosen states and every action, a fraction η
   of the next-state probability is moved onto one random state outside the true
   support:
   `M(·|s,a) = (1 − η) P(·|s,a) + η · 1[target]`.
   This makes TV(M(·|s,a), P(·|s,a)) exactly η for every perturbed pair.
   η ∈ {0.05, 0.1, 0.2, 0.4}.
3. **Placements** (only this varies):
   - `on_path`: the 8 non-terminal states most visited by the optimal policy
     (states 0, 1, 14, 22, 23, 31, 39, 47; 28% of optimal-policy occupancy).
   - `rare`: the 8 non-terminal states least visited by the optimal and behavior
     policies (states 33, 34, 40, 48, 50, 57, 58, 60; ~0% occupancy).
   - `uniform`: 8 random non-terminal states, redrawn per seed.
4. **Held fixed across placements:** number of perturbed pairs, η, hence identical
   max TV (= η) and mean TV error. Per seed, π₀ and the KL state weights are identical:
   behavior cloning on a 10K-transition dataset from an ε-greedy (ε = 0.2) optimal policy,
   exactly as in `frozenLake.py`.
5. **Optimization:** the soft (KL-regularized) value-iteration sweep from
   `frozenLake.py`, 30 temperatures from τ = 10 to 0.001, giving a curve of
   optimization pressure d = √KL(π‖π₀) (state-weighted by the data).
6. **Evaluation:** true return J and imagined return Ĵ computed exactly by dynamic
   programming on the true and perturbed tables. True reward is used in both, so all
   gaps come from dynamics error.
7. **Control:** η = 0 gives max |J − Ĵ| = 0.

## Metrics

| Metric | Definition |
|---|---|
| d* | d at which true return J peaks (onset of exploitation) |
| Collapse | J at peak − J at maximum pressure (severity after the peak) |
| Regret at max pressure | J* (optimal, 0.415) − J at maximum pressure |
| Value-weighted optimistic error | Σ over perturbed (s,a) of d_π₀(s) · π₀(a\|s) · max(0, Σ_s' (M − P)(s'\|s,a) V*(s')): how much the model overstates next-state value, weighted by how often π₀ is there |

## Results

### Regret at maximum pressure (mean ± s.e., 20 seeds)

| δ (TV) | On optimal path | Uniform random | Rarely visited |
|---|---|---|---|
| 0.05 | 0.073 ± 0.015 | 0.019 ± 0.006 | 0.001 ± 0.000 |
| 0.10 | 0.190 ± 0.021 | 0.062 ± 0.014 | 0.001 ± 0.000 |
| 0.20 | 0.261 ± 0.024 | 0.137 ± 0.026 | 0.001 ± 0.000 |
| 0.40 | 0.309 ± 0.023 | 0.230 ± 0.025 | 0.046 ± 0.018 |

### Full summary

| δ | Placement | d* | Peak J | Final J | Collapse | Runs with a peak |
|---|---|---|---|---|---|---|
| 0.05 | on_path | 0.491 ± 0.037 | 0.381 | 0.342 | 0.039 ± 0.012 | 50% |
| 0.05 | rare | 0.392 ± 0.002 | 0.414 | 0.414 | 0.000 | 0% |
| 0.05 | uniform | 0.407 ± 0.019 | 0.402 | 0.395 | 0.006 ± 0.003 | 15% |
| 0.10 | on_path | 0.373 ± 0.026 | 0.340 | 0.224 | 0.115 ± 0.018 | 95% |
| 0.10 | rare | 0.399 ± 0.002 | 0.414 | 0.414 | 0.000 | 0% |
| 0.10 | uniform | 0.410 ± 0.029 | 0.384 | 0.353 | 0.031 ± 0.011 | 60% |
| 0.20 | on_path | 0.389 ± 0.033 | 0.286 | 0.154 | 0.132 ± 0.019 | 85% |
| 0.20 | rare | 0.403 ± 0.002 | 0.414 | 0.413 | 0.000 | 0% |
| 0.20 | uniform | 0.386 ± 0.031 | 0.350 | 0.277 | 0.073 ± 0.020 | 70% |
| 0.40 | on_path | 0.343 ± 0.055 | 0.228 | 0.106 | 0.123 ± 0.015 | 95% |
| 0.40 | rare | 0.381 ± 0.009 | 0.409 | 0.369 | 0.040 ± 0.017 | 40% |
| 0.40 | uniform | 0.371 ± 0.048 | 0.296 | 0.184 | 0.111 ± 0.017 | 95% |

("Runs with a peak": final J at least 0.01 below the peak. Where there is no peak, d*
is simply the largest d reached.)

### Which error measure tracks exploitation? (Spearman ρ)

| Measure | vs collapse (all runs) | vs regret (all runs) |
|---|---|---|
| Mean TV error | +0.35 | +0.46 |
| Value-weighted optimistic error (π₀ occupancy) | **+0.72** | **+0.79** |
| Max single-pair optimistic value error | +0.05 | +0.12 |

Within each η, where mean and max TV are identical by construction, value-weighted
error vs collapse: ρ = +0.61 (η = 0.05), +0.72 (0.10), +0.76 (0.20), +0.54 (0.40).

## Analysis

1. **Placement dominates at equal δ.** At δ = 0.10, errors on the optimal path cause
   about 3× the regret of uniform errors, and errors in unvisited states cause none.
   Unvisited-state errors stay harmless up to δ = 0.2. Raw δ cannot explain this,
   since it is identical within each row.
2. **Value-weighted error predicts severity.** It correlates with collapse at
   ρ ≈ 0.54–0.76 even when TV error is held constant. Raw TV correlates only through
   η itself. The worst single-pair error is uninformative (ρ ≈ 0.05), so it is the
   *visitation-weighted total* that matters, not the largest single mistake.
3. **Onset barely moves.** d* stays around 0.34–0.49 for every placement and size.
   Placement controls *how much* damage exploitation does, not *when* it starts.
   Onset appears to be set by π₀ and the optimizer; severity by on-policy error.
4. **Large enough optimistic errors pull the policy into new territory.** At δ = 0.4,
   40% of runs exploit errors placed in previously unvisited states: the optimizer
   detours to reach them.
5. **Implication for the theory.** A worst-case δ is too coarse to predict exploitation
   damage. The safe-horizon test (RQ3) should compare raw δ against a value-weighted,
   on-policy δ, and check separately which predicts onset and which predicts severity.

## Caveats

- `rare` states have ~0 occupancy under both policies: they are closer to *unreached*
  than *rare*. A follow-up should use low-occupancy but reachable states.
- Perturbation targets are random, so some errors are pessimistic (pointing at holes).
  This is why imagined return starts *below* true return for `on_path`.
- Errors are injected, not learned. Learned models make structured errors; the next
  check is whether value-weighted error of *learned* models predicts collapse equally well.
- The value-weighted measure uses the true V*, available only in tabular settings.
  Neural settings need a proxy (e.g. the learned critic).
- d here is weighted by the dataset's state distribution (as in `frozenLake.py`), not
  by the optimized policy's own trajectories.

## Next steps

1. Learned tabular models (N sweep, fill-rule ablation): does value-weighted error of a
   learned model predict collapse?
2. Replace `rare` with low-occupancy, reachable states.
3. MLP ensemble on FrozenLake with a critic-based value-weighted error proxy.
4. Report onset (d*) and severity (collapse/regret) as separate outcomes in all later
   scaling fits.

## Reproduce

```bash
cd experiments
pip install gymnasium scipy matplotlib numpy
python same_error.py                 # ~8 min on 2 CPU cores
python same_error.py --etas 0.2 --seeds 2 --out /tmp/smoke   # quick smoke test
```

Outputs in `results/same_error/`: `runs.csv` (one row per run), `summary.csv`,
`curves.npz` (J, Ĵ, d per temperature for every run), `same_error.png`, `log.txt`.
