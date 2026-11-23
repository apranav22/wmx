# Experiment log

What we ran, what it tested, what came out. Commands and phases are in `RUNNING.md` and `PLAN.md`.

## Questions
1. **Form.** Does true return vs d follow Gao et al.: d(α − β log d) for RL, d(α − β d) for best-of-n?
2. **Scaling.** How do d\*, peak true return and the imagined–true gap scale with data N, model size and horizon H?
3. **Safe horizon.** Does exploitation start at H > √(ε/δ) (Bhamidipaty et al. 2026)?
4. **Mechanisms.** Which properties of env, data and model cause it?
5. **Detection.** Does ensemble disagreement find d\* without real rollouts?

## Exp 0 — FrozenLake, learned count model (2026-11-19)
`src/wmx/tabular/frozenlake.py` · `scripts/frozenlake_sweep.py` · `analysis/frozenlake_fit.py` · `reports/frozenlake/summary.md`

FrozenLake 8×8, slippery, γ 0.99, 200 steps. Data: optimal policy + 20% random actions. Count-MLE dynamics; reward
and terminals known, so all error is dynamics error. π₀: BC, add-0.1 smoothing. Optimizer: mirror descent, η 0.05.
Exact evaluation in both MDPs. 30 seeds, N 500–100K.

| Finding | Evidence |
|---|---|
| Exploitation shrinks with data | exploited 80–97% at N ≤ 5K, 53% at 10K, 0% at ≥ 50K |
| d\* grows with N | ~N^0.10; held-out N = 10K: predicted 2.05, observed 2.47 ± 0.09 |
| Peak gain grows with N | ~N^0.34; held-out: predicted 0.318, observed 0.328 |
| Gao log form fits the mean curve | R² 0.84–0.99 on seed means; poor per seed at small N |
| Fill rule barely matters | uniform / self / hole within noise at every N |
| √(ε/δ) onset heuristic fails | drop tracks δ (ρ 0.93), not √δ/(1−γ) (ρ 0.23); threshold varies with γ. Not a test of Theorem 2; see Analysis |
| Disagreement stopping works | regret 4–8× lower than optimizing to the end (λ tuned on N = 2K only) |

## Exp 0b — FrozenLake follow-ups (2026-11-19)
`analysis/frozenlake_next.py` · `reports/frozenlake/next_summary.md`

| Test | Result |
|---|---|
| H-step rollouts, γ fixed | drop tracks δ (ρ 0.92), not H·√δ (ρ 0.03–0.29). H = 1 already exploits 90% at N = 500 |
| MOPO penalty, λ 0.03–10 | small λ delays the peak slightly at 10K; large λ suppresses all gains |
| Best-of-n, n ≤ 4096 | no peak within range; log and quad forms both fit (R² ≈ 0.99) |
| Deterministic dynamics | no exploitation |
| Behavior noise ε | ε 0: little exploitation; ε 0.5: larger d\* |
| Dense reward | same pattern as sparse |
| Seed spread | no pre-optimization feature predicts it (\|ρ\| ≤ 0.21) |

## Exp 1b — Same error, different placement (2026-10-22)
`experiments/same_error.py` · `reports/same_error/README.md` · ported from scaling-wms @ 0e88708

True dynamics + injected error of exact TV size η on 8 states. Only the placement varies.

| Finding | Evidence |
|---|---|
| Placement sets severity | on-path errors: ~3× the regret of uniform; rarely visited states: none |
| Value-weighted error predicts collapse | ρ 0.54–0.76 within δ; 0.79 vs 0.46 for raw TV |
| Placement does not set onset | d\* barely moves. Report onset and severity separately |

## Analysis: safe horizon (2026-11-22)
Theorem 2 (Bhamidipaty et al.): if 1/(1−γ) ≤ H(ε, δ), no policy pair is inverted by more than ε. Here
δ = **max** over all (s, a) of TV, R ∈ [0, 1], and the bound is B = h − h/(1 + (h−1)δ) with h = 1/(1−γ).
It is a worst-case sufficient condition. It never predicts that exploitation *will* happen.

Our tests read it as a predictive onset law. Three mismatches:

| Theorem | Our test |
|---|---|
| δ = max TV over all (s, a) | δ = 0.9-quantile over visited (s, a) |
| horizon = 1/(1−γ) | γ sweep (correct), H-step rollout length (not in the theorem) |
| ε-inversion of a policy pair | ≥ 20% drop of true return from its peak |

Checked against Theorem 2 directly (`results/frozenlake/main.csv`, step 0, seed means):

| N | δ (q0.9) | δ (max) | B at γ 0.9 | B at γ 0.99 |
|---|---|---|---|---|
| 500 | 0.487 | 0.969 | 8.1 | 98.0 |
| 10,000 | 0.105 | 0.968 | 4.9 | 91.2 |
| 100,000 | 0.034 | 0.961 | 2.3 | 77.0 |

- **Vacuous everywhere.** Gaps can't exceed 1 (one sparse reward); B ≥ 2.3 in every cell. B < 1 needs
  δ < 0.012 (γ 0.9) or δ < 1e-4 (γ 0.99).
- **Consistent, not refuted.** Observed inversions (e.g. 0.15 at N = 2K) are ~600× below B.
- **Max δ carries no signal.** ≈ 0.96 at every N while exploited fraction goes 97% → 0%.
- **Quantile δ is just N.** δ ∝ N^−0.499: sampling noise. "δ predicts drop" is "N predicts drop".
- **H was never the theorem's horizon.** With γ fixed it predicts no H dependence. Errors in each state's
  Q̂ still compound over the real trajectory (h = 100), so H = 1 is enough to exploit.

Where the slack is: the simulation lemma gives J_T̂(π) − J_T(π) = Σ_t γ^{t+1} E_{d_t^π}[(T̂ − T)(·|s,a) · V_T^π]
exactly. The theorem replaces the on-policy, signed, value-weighted error with max TV × max V. Exp 1b
isolates the dropped terms: at identical max δ, placement changes regret 3× or to 0.

## Claims by strength
| Claim | Status |
|---|---|
| Learned count models are ε-inverted for N ≤ 20K | Exact (exact evaluation in both MDPs) |
| Theorem 2's guarantee is vacuous in all our cells | Exact (arithmetic) |
| Max-TV δ cannot predict onset here | Exact (constant δ, outcomes 0–97%) |
| No function of (δ, γ) predicts severity | Exact counterexample (Exp 1b, δ fixed by construction) |
| Gao log form | Fit-based (R²); best-of-n shows no peak |
| d\* ∝ N^0.10 | Fails held-out: 2.05 vs 2.47, z = +2.6 incl. prediction error (`analysis/scaling.py`) |
| Disagreement stopping rule | Tabular only: error here is variance, which a bootstrap measures; neural-model bias may not show up |

## Analysis: why d\* ∝ N^0.10 is weak (2026-11-22)
Per-seed d\* (argmax of true return) vs d at the end of optimization, `results/frozenlake/main.csv`:

| N | d\* (sd) | d at end | peak at end | drop |
|---|---|---|---|---|
| 500 | 1.56 (0.85) | 5.72 | 0% | 52% |
| 2,000 | 1.52 (0.54) | 5.31 | 0% | 66% |
| 5,000 | 2.05 (0.39) | 4.63 | 0% | 43% |
| 10,000 | 2.47 (0.48) | 4.32 | 3% | 25% |
| 20,000 | 2.98 (0.37) | 3.95 | 13% | 8% |
| 50,000 | 3.33 (0.14) | 3.52 | 60% | 1% |
| 100,000 | 3.36 (0.06) | 3.37 | 97% | 0% |

- **d\* is capped.** At N ≥ 50K there is no peak; d\* is where the converged policy sits, ≈ d(π\*) ≈ 3.4. Longer runs
  won't move it. A power law in N cannot hold past ~20K.
- **The fit range is noise.** Exponent fit on N 500–5K, where d\* is flat (1.55, 1.76, 1.52, 2.05) within ~1 sd.
- **Usable range is ~1.3 decades** (500–10K). Too narrow to pin an exponent.

To give the law a fair test:
1. **Widen the exploited regime.** Larger / random maps so coverage stays incomplete over 3+ decades of N.
2. **Denser N, more seeds** inside it. Seed sd is 0.4–1.0, so SE ≈ 0.1–0.2 at 30 seeds.
3. **Fit Gao-style.** Fit α, β per seed, d\* = exp(α/β − 1); fit α(N), β(N); bootstrap CIs over seeds.
4. **Handle no-peak seeds** explicitly (exclude, or model d\* relative to d(π\*)).
5. **Pre-register the holdout.** Hold out the largest exploited N; pass = observed within the 95% prediction interval.

## Probe: Arnav's pipeline at base settings (2026-11-22)
`wmx.train.frozenlake`, `configs/frozenlake/base.yaml` (γ 1.0, H 100, SGD lr 1.0, fill self, π₀ ε 1e-3),
N ∈ {500, 2K, 10K, 50K} × 5 seeds, mc_episodes 500. ~40 s/run. Not committed (scratch run).

| N | R(π₀) | peak true | true at end | imagined at end | d\* (sd) | d at end | peak at end | exploited |
|---|---|---|---|---|---|---|---|---|
| 500 | 0.218 | 0.324 | 0.189 | 0.732 | 1.61 (1.14) | 4.10 | 0% | 80% |
| 2,000 | 0.230 | 0.472 | 0.221 | 0.900 | 1.99 (0.32) | 6.16 | 0% | 100% |
| 10,000 | 0.250 | 0.581 | 0.478 | 0.776 | 3.80 (1.73) | 5.27 | 0% | 40% |
| 50,000 | 0.255 | 0.619 | 0.609 | 0.658 | 3.08 (0.16) | 4.67 | 40% | 0% |

Ceiling (exact optimum, undiscounted, 100 steps): 0.641.

- **Same pattern as ours.** Exploitation at low N, gone by 50K. Not an artifact of γ, optimizer, fill or π₀ smoothing.
- **d\* is ~2, not 0.21.** The expected values in `RUNNING.md` come from the old pilot; his own check will fail.
- **Same ceiling.** No peak at 50K; d\* non-monotone (10K > 50K). Power-law problem unchanged.
- **Peak gain is cleaner.** 0.11 → 0.24 → 0.33 → 0.36, monotone; a better scaling target than d\*.
- **γ = 1 is outside Theorem 2** (needs γ < 1). The γ = 1.0 column of `safe_horizon.yaml` can't test it.

## Plan: scaling on larger maps (2026-11-22)
1. **Canonical pipeline = Arnav's** (`wmx.train.frozenlake`). Ours (`wmx.tabular`) stays as a settings cross-check.
2. **Random maps.** `map_name: random`, `map_size`, `map_p`, `map_seed`, `time_limit`. Bases: `base_12x12.yaml`,
   `base_16x16.yaml` (p 0.85, optimum 0.79 / 0.81).
3. **Analysis.** `analysis/scaling.py`: d\*, Gao fits, valid cells, pre-registered held-out test. Re-run on our old
   main sweep: d\* fails (z +2.6), peak gain passes (z +0.7).
4. **HPC.** Stage A `pilot_<size>.yaml` (8 N × 5 seeds) locates the exploited window; stage B `scaling_<size>.yaml`
   (~12 N × 30 seeds). Commands in `RUNNING.md` §4.

## Compute budget: 300 A100-hours (2026-11-22)
- **FrozenLake uses no GPU.** Tabular, 1 CPU per run. Run on CPU partitions, rtx2 or a laptop
  (16x16 stage B ≈ 72 CPU-h; ~10 h on an 8-core Mac).
- **Spend A100 hours on Dreamer / Crafter only.** The proposal's grid (4 N × 4 sizes × 3 H × 5 seeds = 240 cells) needs
  ≤ 1.25 A100-h per cell; rtx2 estimates 8–10 h per cell at size S. It does not fit as planned.
- **Levers:** one frozen WM per (N, size), shared across H and seeds; pack several small (XS / S) runs per GPU;
  fewer seeds (tabular already gives seed variance); evaluate less often.
- **Order:** measure (≤ 5 h) → online dataset run → reduced grid → reserve ~20%. Size the grid from the measurement.

## Next tests
1. **Real onset test.** Exp 1b-style injected error with exact max δ; sweep γ; check onset h\* ∝ δ^−1/2.
2. **Tightness sanity.** Reproduce the paper's 2-state construction in our code; gap must equal B exactly.
3. **Fill hypothesis.** Deterministic env + `optimistic` fill should exploit; with uniform fill it doesn't.
4. **Value-weighted on-policy error.** Log (T̂ − T)·V along the optimization path; compare with δ as a predictor of drop.

## Caveats
- **Two FrozenLake pipelines.** Ours vs Arnav's `wmx.train.frozenlake`: γ 0.99 vs 1.0, H 200 vs 100, mirror descent
  vs SGD on logits, fill uniform vs self, π₀ smoothing 0.1 vs 1e-3. His "d\* ≈ 0.21 at N = 2K" (`RUNNING.md`) is from
  his 5-seed pilot and is not comparable with our ≈ 1.5.
- **"Slip 0.2" in the proposal is wrong.** 0.2 is the behavior ε; the env uses stock slippery dynamics.
- **Our code is untested.** The 15 tests cover only Arnav's pipeline.

## Elsewhere
- `~/Downloads/dream_exploitation/`: first pilot (2026-10-19).
- scaling-wms `experiments/dreamer/`, `third_party/dreamerv3_torch/`: Dreamer on Crafter (rtx2). Uncommitted, only copy.

## To do
1. Pick one canonical FrozenLake pipeline; port our follow-ups into the config/sweep framework.
2. Answer the open items in `DECISIONS.md` from the results above.
3. Phase 1 planning arm: our best-of-n, once ported.
4. Phase 2: commit the Dreamer code, then move it here.
5. Phases 3–6.

## Log
- **2026-11-22.** Rebased our work onto Arnav's restructured `main` (a0b3e9c) as local branch
  `frozenlake-exp0-on-main`; no conflicts, his 15 tests pass, our code runs. Ported Exp 1b. Added docs. Squash at EOD.
- **2026-11-22.** Re-read Theorem 2. Our safe-horizon sweeps test a predictive reading, not the theorem; its bound is
  vacuous in every cell. Added Analysis, Claims by strength, Next tests.
- **2026-11-22.** Found d\* is capped by convergence at N ≥ 50K. Probed Arnav's pipeline (20 runs): same pattern,
  same ceiling, d\* ≈ 2 not 0.21.
- **2026-11-22.** Added random maps, `analysis/scaling.py`, pilot/scaling sweeps for 8x8 / 12x12 / 16x16, SLURM notes.
  17 tests pass.
- **2026-11-22.** lr probe, 12x12, N = 5K, 2 seeds: lr 1.0 peaks at step 325 (d\* 3.3–4.4), true 0.36 / 0.52 → 0.27 /
  0.31, imagined → 0.97; both seeds exploited. lr 3 / 10 peak by step 100 / 25 (too coarse at `every` 25). Keep lr 1.0.
- **2026-11-22 19:10.** Stage A launched on the Mac (CPU): `pilot_{16x16,12x12,8x8}.yaml`, 120 runs, 7 parallel.
  Runs from a clean detached worktree `../wmx-runs` at f519d68 so `git.txt` is not dirty; results in
  `../wmx-runs/results/runs/pilot_*`. Ignored `uv.lock` (f519d68) for the same reason.
- **2026-11-22 21:32.** Moved stage A to crunchy1 (CIMS, 64 cores): repo `/scratch/pa2896/wmx-runs` at f519d68,
  CPU-only torch venv on scratch, tmux `stageA`, 24 workers at nice 10, logs `/scratch/pa2896/stageA/logs`.
  Mac runs stopped (they were thermally throttled; none of the 16x16 runs finished in 2 h).
- **2026-11-22.** Scope: the final talk is 5 min, so it presents Crafter and Sokoban only. The full list stays
  (FrozenLake, Crafter, MuJoCo, Sokoban, mechanisms 5a–d); FrozenLake becomes method validation for the report.
  The 300 A100-h go to Crafter and Sokoban.
- **2026-11-22 21:49.** Stage B automated on crunchy1: tmux `stageB` runs `/scratch/pa2896/stageB/watch.sh`. It waits
  for stage A, writes reports to `/scratch/pa2896/stageA/reports/`, picks the map and grid with
  `analysis/pick_stage_b.py` (`stageB/decision.md`), runs the sweep (24 workers, nice 10), then `scaling.py` →
  `stageB/report/`. Generated files stay outside the repo so `git.txt` stays clean.
- **2026-11-22 21:45.** Stage A 8x8 (38/40 runs): exploited window is N = 300–3000 only. N = 10K: 40% exploited;
  N ≥ 30K: 60–100% of seeds never peak (true return still rising at 5000 steps), d\* ≈ 3.2, gain 0.37 (the ceiling).
- **2026-11-22 22:10.** Stage A 12x12 (24/40): band N = 1K–10K; N = 300 never moves (π₀ 0.01, no reward in data).
  d\* rises with N (2.75 → 4.20), unlike 8x8. Fixed `scaling.py` crash on runs with d ≡ 0 (empty Gao fit); the
  watcher uses a fixed copy in `stageB/` so the repo on crunchy1 stays clean.
- **2026-11-22 22:27.** Stage B now runs every map with a band ≥ 3 cells, smallest first (rule change in
  `DECISIONS.md`). Dry run: 8x8 (300–3K) and 12x12 (1K–10K), both WEAK, 360 runs each. Added `EXPERIMENTS.md`.
- **2026-11-22 22:45.** Stage A 12x12 done (40/40). Band N = 1K–10K (exploited 100 / 80 / 60%). Converges to
  d ≈ 4.4 (8x8: 3.24); 96% of the ceiling 0.793 at N = 1M. d\* in band 2.75 / 3.14 / 4.20 (ρ 0.59, p 0.02) =
  0.62 / 0.71 / 0.95 of d_conv: rising, but toward the bound.
- **2026-11-22 23:00.** Burst: OOD only, account `csci_ga_3033_125-2026fa`, A100 `c12m85-a100-1`, idle-GPU
  shutdown at 20 min. Env built on burst scratch (torch 2.14.1+cu126, numpy 1.26.4, crafter OK).
  Ported Dreamer to wmx branch `crafter-dreamer`: `experiments/dreamer/` + vendored `third_party/dreamerv3_torch/`;
  rtx2/Windows parts dropped; actor-critic resume (`latest_ac.pt` with optimizers); `--stop_after_bc`;
  `bench.py`; burst Slurm scripts; CPU `smoke.sh`.
