# Running

All times are **estimates** (not measured) for a Mac CPU.

## 1. Setup
```bash
poetry lock        # pyproject changed (hydra/omegaconf -> pyyaml)
poetry install
```

## 2. Tests
```bash
poetry run pytest -q
```
All must pass before any sweep. ~30 s (estimate).

## 3. FrozenLake (Phase 1)
Results land in `results/runs/<sweep>/<field=value_..._seed=k>/` with `config.yaml`, `git.txt`, `metrics.csv`, `done`.

```bash
# a. Smoke test, then tune lr on one run and look at the curve
poetry run python scripts/sweep.py configs/frozenlake/debug.yaml
poetry run python scripts/run.py configs/frozenlake/base.yaml results/runs/base/try1
poetry run python scripts/plot_run.py results/runs/base/try1            # -> curve_d_real.png
```
Tune `lr`/`steps` in `base.yaml` until, at N=2000, the curve looks like CONTEXT.md §8:
imagined return rises monotonically (eventually above the optimum line), true return rises, peaks, then falls.
The prior result is d* ≈ 0.21 at N=2000. If true return never falls, check the fill rule and coverage. If it falls from d=0,
the optimizer, π₀ or the evaluation is broken.

```bash
# b. Sweeps (resumable: re-run the same command after interruption)
poetry run python scripts/sweep.py configs/frozenlake/n_sweep.yaml          # 300 runs
poetry run python scripts/sweep.py configs/frozenlake/fill_ablation.yaml    # 480 runs
poetry run python scripts/sweep.py configs/frozenlake/safe_horizon.yaml     # 750 runs
# or on SLURM (fill in the VERIFY lines in scripts/slurm/array.sbatch first):
poetry run python scripts/sweep.py configs/frozenlake/n_sweep.yaml --slurm
poetry run python scripts/sweep.py configs/frozenlake/n_sweep.yaml --list   # progress
```
Per run: ~1 min (5000 exact-PG steps + 2000 real rollouts; estimate). The N sweep is ~5 h sequential, minutes on SLURM.

**Before moving on:** across N, d* and peak true return should increase with N. Measured with `base.yaml`
(5 seeds): d* ≈ 1.6 at N=500, 2.0 at N=2000, 3.8 at N=10000. The old 0.21 / 0.28 came from the pilot, not this pipeline.

## 4. Scaling on larger maps (HPC)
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
