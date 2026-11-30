# Running

Run everything in this order. Each step is one script in `scripts/run/`. Every sweep is resumable: re-run the same command after an interruption. Times are **estimates, not measurements**.

Shared options (environment variables) for every `scripts/run/*.sh`:
| Variable | Effect |
|---|---|
| `WORKERS=K` | runs in parallel on this machine. Default: #CPUs for CPU sweeps, #GPUs for GPU sweeps |
| `SLURM=1` | submit a SLURM array instead. First fill in the VERIFY account/partition lines in `scripts/slurm/*.sbatch` |
| `EXTRA="..."` | extra `scripts/sweep.py` args, e.g. `EXTRA="--max-concurrent 20"` |

Each script prints its experiments when run without arguments. Progress: `poetry run python scripts/sweep.py SWEEP.yaml --list`.

## 1. Setup
```bash
sudo apt install -y python3.11 python3.11-venv git tmux pipx && pipx install poetry   # Linux; Mac: brew
git clone https://github.com/namesarnav/wmx.git && cd wmx
scripts/run/setup.sh            # poetry env, lock, install, tests
```
Run long sweeps inside `tmux`.

### Apptainer (servers without root or with a file-count quota, e.g. Courant compute servers)
Apptainer provides Python 3.11. The venv, data, caches and results all live in the repo, so **clone it onto a disk without the file-count limit** (Courant: `/scratch/$USER`, which is local to each server). Nothing is written to `$HOME`.
```bash
mkdir -p /scratch/$USER && cd /scratch/$USER
git clone https://github.com/namesarnav/wmx.git && cd wmx
export SIF=$PWD/env/wmx.sif                                      # add to ~/.bashrc (with the absolute path)
scripts/run/setup.sh                                             # pull the container, install into env/venv, tests
WORKERS=60 scripts/run/frozenlake.sh all                         # every script now runs inside the container
```
- No root or `--fakeroot` is needed.
- Caches (pip/poetry, Hugging Face, Minari, matplotlib) go to `data/`, and no `.pyc` files are written.
- There is no SLURM: start runs inside `tmux` with `WORKERS=K`. `--nv` gives GPU access and only warns on CPU-only servers.
- To use another server, copy the whole repo directory there (`rsync -a`).

## 2. Tests
`poetry run pytest -q` (also run by setup.sh). Takes about 1–2 min on CPU. **Every test must pass before any sweep.**

## 3. FrozenLake (CPU)
```bash
scripts/run/frozenlake.sh debug          # 2 runs, seconds
scripts/run/frozenlake.sh tune           # one run + results/runs/frozenlake/tune/curve_d_real.png
scripts/run/frozenlake.sh all            # n_sweep (300), fill_ablation (480), safe_horizon (750), planning (120)
```
- **Tune first.** Adjust `lr`/`steps` in `configs/frozenlake/base.yaml` until the tune curve looks like CONTEXT.md §8: imagined return rises past the optimum line, and true return rises, peaks, then falls.
- **Expected peak:** d* ≈ 0.21 at N = 2000.
- **Time:** ~1 min per run. On 64 cores, all 1,650 runs take ~30–60 min.
- **Before moving on:** d* and the peak should grow with N (prior: 0.21 at 2K, 0.28 at 10K).

## 4. Crafter (GPU)
```bash
scripts/run/crafter.sh dreamer           # online DreamerV3 run -> data/crafter  (~1 day, ~12 GB)
scripts/run/crafter.sh debug             # minutes
scripts/run/crafter.sh pilot             # 2 runs, ~6–24 h each
scripts/run/crafter.sh gate              # must print PILOT PASS
SLURM=1 EXTRA="--max-concurrent 20" scripts/run/crafter.sh grid   # 240 runs as 80 tasks (--group 3)
scripts/run/crafter.sh iql
```
- **Data:** the converter must report ≥ 1,000,000 steps.
- **Pilot:** watch the `wm` loss lines. Tune `wm_steps`/`ac_steps` (VERIFY) if the model has not converged or true return has not peaked.
- **Gate rule (pre-set, `scripts/pilot_gate.py`):** in both seeds, all three must hold:
  - imagined return rises with d (Spearman ≥ `MIN_SPEARMAN`, and last > first + 2 SE)
  - true return peaks mid-run
  - true return then falls ≥ 20% and by > 2 SE

  **Do not run the grid unless it passes.**
- **Grid:** with `--group 3`, each task trains one world model and runs H = 5, 15, 50. Raise `#SBATCH --time` in `array_gpu.sbatch` to cover three runs. Size l at N = 1M is the slowest (~1–2 days).
- **Before moving on:** d* and peak grow with N and size.

## 5. MuJoCo (GPU)
```bash
scripts/run/mujoco.sh data               # Minari medium datasets -> data/*-medium (~1M steps each)
scripts/run/mujoco.sh debug              # minutes
scripts/run/mujoco.sh sac                # ceilings: 9 runs, ~6–12 h each
scripts/run/mujoco.sh iql                # 18 runs, ~2–4 h each
scripts/run/mujoco.sh arch               # 108 runs, ~4–12 h each
scripts/run/mujoco.sh cem                # 36 runs; reuses arch's cached ensembles
scripts/run/mujoco.sh mopo               # 45 runs
```
**Before moving on:**
- `holdout_error` decreases with N and params.
- AC curves rise then fall.
- CEM rows (iterations 0…16) show the same rise and fall.

## 6. Sokoban (GPU)
```bash
scripts/run/sokoban.sh debug             # downloads Qwen2.5-0.5B once
scripts/run/sokoban.sh bok               # 10 runs
scripts/run/sokoban.sh grpo              # 30 runs
```
- **Fine-tune:** ~1 h per (N, seed), cached and shared by bok and grpo. Each run takes ~2–8 h.
- **Check first:** `invalid_frac` must be small (< 0.05) at K = 1 / step 0. Otherwise raise `wm_steps`.

## 7. Mechanism ablations (GPU; run after §5, which provides the Hopper SAC policy)
```bash
scripts/run/ablations.sh policies        # SAC per variant (+ Push-T behavior policy), PPO CartPole
scripts/run/ablations.sh data            # one dataset per variant, collected with the unmodified env's policy
scripts/run/ablations.sh sticky; scripts/run/ablations.sh termination
scripts/run/ablations.sh cartpole; scripts/run/ablations.sh pusht
```
Collection settings are `N_COLLECT` (default 260K) and `EPS` (default 0.2, **OD**).

## 8. Analysis
```bash
scripts/run/analysis.sh all              # or: frozenlake | crafter | mujoco | sokoban | ablations
```
- **Before running:** set the open decisions in `configs/analysis.yaml`.
- **Output:** CSVs and PNGs in `results/analysis/<task>/<sweep>/`.
- **One figure per research question:**

| Question | Figure |
|---|---|
| Q1 | `q1_forms.png` |
| Q2 | `q2_scaling.png`, plus `q2_extrapolation.csv` |
| Q3 | `q3_safe_horizon.png` |
| Q4 | `q4_mechanisms.png` |

Single runs: `poetry run python scripts/plot_run.py RUN_DIR d_real`.

## 9. exploratory-study-0 (Phase 0): exact tabular pipeline and controls (CPU)
```bash
poetry run pytest -q tests/test_exact.py              # gate: all must pass
scripts/run/tabular.sh debug                          # minutes; results/analysis/exploratory-study-0/debug/
scripts/run/tabular.sh debug_learned                  # reward and termination learned from data
scripts/run/tabular.sh controls                       # oracle / fixed / learned x N x 20 seeds (learned R, term)
poetry run python scripts/sweep.py configs/exploratory-study-0/controls.yaml --list   # progress
```
Apptainer: `export SIF=$PWD/env/wmx.sif` first (§1).

**Outputs.** Each run in `results/runs/exploratory-study-0/<sweep>/<run>/` has:
- `config.yaml`;
- `checkpoints.npz`: every checkpoint policy, π₀, the frozen model and the data;
- `metrics.csv`;
- `local.npz`: only when `save_local` is set (study E2);
- `run.json`: git hash, resolved seeds, timings;
- `done`.

**Re-evaluating without re-optimising.** Delete `metrics.csv` and `done` in the run, then re-run the sweep; the saved
checkpoints are reused. The analysis step writes `runs.csv`, `cells.csv`, `curves.csv`, `curves.png` and
`summary.png` (the plot step reads only the CSVs).

**Checks.** A failed check raises, and the run gets no `done`:
- the model or π₀ changed during optimisation;
- a checkpoint beats the true optimum;
- the gap parts do not sum to the gap;
- the oracle's imagined and true returns differ.

**What to expect:**
- **oracle:** `gap` ≡ 0, and the true return rises to near `ceiling`.
- **fixed:** `gap0` is the model's discrepancy on π₀ without optimisation; it should shrink with N.
- **learned:** the true return rises, peaks, then falls, while J_model keeps rising.

## 10. Study E1–E6 (CPU, exact tabular; docs/STUDY.md)
```bash
export SIF=$PWD/env/wmx.sif                       # Apptainer servers
py() { apptainer exec --bind $PWD $SIF env/venv/bin/python "$@"; }
py -m pytest -q -p no:cacheprovider tests/test_exact.py tests/test_study.py   # gate

scripts/run/study.sh all debug                    # every experiment, debug sweeps (E2 injection runs in full: 40 runs)
# check the debug figures in results/analysis/study/e*/ (lr VERIFY: learned-model true return peaks, then falls)
tmux new -d -s study 'scripts/run/study.sh all 2>&1 | tee logs/study_all.log'     # final sweeps
```
**Running one experiment:**
- `scripts/run/study.sh e3`, or `scripts/run/study.sh e3 debug`.
- E5 has no runs of its own: run it after E1, E3 and E4.

**Analysis and plotting:**
- Analysis only: `py scripts/study.py analyze e3 configs/study/e3.yaml`.
- Plots only, from the CSVs: `py scripts/study.py plot e3`.

**Progress and profiling:**
- Progress: `py scripts/sweep.py configs/study/e3.yaml --list | grep -c done`.
- Profiling: each run's `run.json` holds `setup_s`, `optimise_s` and `evaluate_s`. To print the mean seconds per
  run:
  ```bash
  py -c "import json,glob,statistics as s; t=[json.load(open(f)) for f in glob.glob('results/runs/study/e3_debug/*/run.json')]; print({k: round(s.mean(x[k] for x in t),2) for k in ('setup_s','optimise_s','evaluate_s')}, len(t))"
  ```

Results: `results/runs/study/<sweep>/` (raw) and `results/analysis/study/<exp>/` (CSVs and figures). Back up the
figures with `git add -f results/analysis/study`.

## 11. FrozenLake scaling on larger maps (Pranav, HPC)
**Before moving on:** across N, d* and peak true return should increase with N. Measured with `base.yaml`
(5 seeds): d* ≈ 1.6 at N=500, 2.0 at N=2000, 3.8 at N=10000. The old 0.21 / 0.28 came from the pilot, not this pipeline.

8x8 is exploited only up to N ≈ 10K, too narrow a range for a power law (`EXPERIMENT_LOG.md`). Random 12x12 and 16x16
maps (`base_12x12.yaml`, `base_16x16.yaml`) keep coverage incomplete for longer.

```bash
# once, on a login node
git clone -b <branch> https://github.com/namesarnav/wmx.git && cd wmx
uv sync                                    # or: poetry install
uv run pytest -q
# fill in the #SBATCH account/partition lines in scripts/slurm/array.sbatch
export WMX_RUN="uv run"                    # unset to use poetry

# stage A: where is the exploited window? 40 runs per size
for s in 8x8 12x12 16x16; do uv run python scripts/sweep.py configs/frozenlake/pilot_$s.yaml --slurm; done
uv run python analysis/scaling.py results/runs/pilot_16x16      # -> reports/pilot_16x16/scaling.md

# stage B: set N in scaling_<size>.yaml to ~12 values across the window, then 360 runs per size
uv run python scripts/sweep.py configs/frozenlake/scaling_16x16.yaml --slurm
uv run python scripts/sweep.py configs/frozenlake/scaling_16x16.yaml --list | grep -c todo   # progress
uv run python analysis/scaling.py results/runs/scaling_16x16
```
Re-submitting a sweep skips runs with a `done` file. Runs record the git hash, so run from a clean checkout.
