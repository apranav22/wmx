# How Far Can You Trust a Dream? Scaling Laws for World-Model Exploitation
Arnav Verma (https://namesarnav.com/) · New York University, Courant

A policy optimized only inside a frozen learned world model exploits the model's errors. As optimization continues,
imagined return keeps rising, while true return rises, peaks and then falls. The goal here is to **predict** this:
how the onset and severity of exploitation scale with dataset size N, model capacity P, optimization pressure
d = √KL(π‖π₀), horizon H (or effective horizon 1/(1−γ)), and data coverage, and whether those relationships
extrapolate to held-out configurations. The method is in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

> **Status: written, not validated.** No component of this codebase has been executed by its author's agent, no test
> result or runtime is claimed, and no scaling law has been found. Run the gate (section 3, step 0) first and expect
> first-run fixes. Live status: `scripts/run/status.sh`.

| Setting | Environment | World model | Policy optimizer | Hardware |
|---|---|---|---|---|
| A (exact) | FrozenLake 8×8, two-route maze, procedural mazes | tabular Dirichlet counts (exact) | exact policy gradient, best-of-K | CPU |
| B (discrete neural) | Sokoban 6×6 | CNN; autoregressive Transformer | PPO in the frozen model | GPU |
| C (continuous neural) | Pendulum (debug), Hopper, HalfCheetah (optional) | probabilistic MLP ensemble | SAC on synthetic data only | GPU (Pendulum: CPU) |
| D (latent) | Crafter | Dreamer-style RSSM | imagination actor-critic | GPU |

Experiment 0 (the original FrozenLake runs) is preserved as exploratory; it is audited, never relabelled confirmatory.

---

## 1. Setup

**NYU / Courant servers (Apptainer; no root, file-count quota).** Clone onto scratch, not `$HOME`:
```bash
mkdir -p /scratch/$USER && cd /scratch/$USER
git clone https://github.com/namesarnav/wmx.git && cd wmx
export SIF=$PWD/env/wmx.sif          # put this line (absolute path) in ~/.bashrc; every script then runs in the container
scripts/run/setup.sh                 # pulls the container, installs into env/venv (all extras), runs the tests
```
**Any other Linux / macOS machine (Poetry, Python 3.11):**
```bash
git clone https://github.com/namesarnav/wmx.git && cd wmx
scripts/run/setup.sh                 # poetry env + lock + install --all-extras + tests
```
Extras: `mujoco` (Hopper, HalfCheetah) and `crafter`. The tabular setting needs neither.
Below, `py` means the project Python:
```bash
py() { if [[ -n ${SIF:-} ]]; then apptainer exec --nv --bind $PWD $SIF env/venv/bin/python "$@"; else poetry run python "$@"; fi; }
```
After a history rewrite on GitHub, update a server with `git fetch && git reset --hard origin/main`.

## 2. How running works

- Every experiment is a **sweep file** (`configs/<setting>/<sweep>.yaml`: a base config + a grid). Run it with
  `scripts/run/<script>.sh <experiment>`; run a script without arguments to list its experiments.
- **Resumable:** a finished run writes `done` and is skipped; re-run the same command after any crash. A run that
  raises writes its traceback to `<run>/failed` (an integrity error is a result: report it, do not delete it).
- **Dry plan:** `py scripts/sweep.py SWEEP.yaml --list` (index, group, run dir, state) or `--manifest plan.tsv`.
- **Parallelism:** `WORKERS=K` (default: all cores for CPU sweeps, one per GPU for GPU sweeps).
- **SLURM:** fill the `VERIFY` lines of `scripts/slurm/*.sbatch` (account, partition, GPU type), then prefix any
  command with `SLURM=1`, or chain sweeps with dependencies: `scripts/slurm/chain.sh --gpu A.yaml B.yaml`.
- **Never delete** `results/`, `results/models/` (cached world models shared between runs) or `data/`.
- Run long commands in `tmux` and keep logs: `mkdir -p logs && <command> 2>&1 | tee logs/<name>.log`.

## 3. Commands to run the experiments (in this order)

### Step 0 — gate (every server, before anything else)
```bash
git fetch && git reset --hard origin/main
py -m pytest -q                                   # every test must pass; report failures, do not run sweeps
scripts/run/presentation.sh tier debug 2>&1 | tee logs/debug_tabular.log     # every tabular/Sokoban debug config
scripts/run/continuous.sh pendulum debug 2>&1 | tee logs/debug_pendulum.log
scripts/run/continuous.sh hopper debug   2>&1 | tee logs/debug_hopper.log    # needs the mujoco extra
scripts/run/frozenlake.sh oracle 2>&1 | tee logs/fl_oracle.log                 # perfect-model control
```

### Setting A — exact tabular (CPU; one server per line is fine)
```bash
# Experiment 0 audit (originals untouched) + untouched held-out N
scripts/run/frozenlake.sh audit;  scripts/run/frozenlake.sh verify
scripts/run/frozenlake.sh n_heldout; scripts/run/frozenlake.sh audit           # second audit scores held-out N
# exploratory-study-0 controls and study E1-E6 (A1 data, A3 optimisers, A4 horizon, A5 errors) + A2 estimator structure
scripts/run/tabular.sh controls
scripts/run/study.sh all debug && scripts/run/study.sh all                     # e1 e2 e3 e4 e5 e6 a2
# controlled mazes: matched-error interventions, coverage, procedural mazes (held-out N and mazes)
scripts/run/presentation.sh m1; scripts/run/presentation.sh m2
scripts/run/presentation.sh m4 && scripts/run/presentation.sh m4_largeN
```

### Setting B — Sokoban CNN and Transformer (GPU)
```bash
scripts/run/sokoban_cnn.sh debug && scripts/run/sokoban_cnn.sh screen        # read total_s in run.json; size the pilot
scripts/run/sokoban_cnn.sh pilot                                              # B1/B2: N x P
scripts/run/sokoban_cnn.sh horizon; scripts/run/sokoban_cnn.sh errors         # B4 horizon, B5 error structure
scripts/run/sokoban_cnn.sh tf_debug && scripts/run/sokoban_cnn.sh tf_screen && scripts/run/sokoban_cnn.sh tf_pilot
scripts/run/sokoban_cnn.sh heldout                                            # after the pilot analysis is frozen
scripts/run/sokoban_cnn.sh analyze
```

### Setting C — continuous control (GPU)
```bash
scripts/run/continuous.sh sac                       # true-simulator SAC: behaviour policies + reference returns (first)
scripts/run/continuous.sh pendulum pilot
scripts/run/continuous.sh hopper pilot              # read run.json timings, then:
scripts/run/continuous.sh hopper data               # C1 (largest N held out)
scripts/run/continuous.sh hopper capacity           # C2 (largest P held out)
scripts/run/continuous.sh hopper horizon            # C4
scripts/run/continuous.sh hopper ensemble           # C5 ablation: ensemble size, deterministic mean
scripts/run/continuous.sh halfcheetah pilot         # optional
scripts/run/continuous.sh hopper analyze; scripts/run/continuous.sh pendulum analyze
```
C3 (optimisation scaling) is the checkpoint sequence inside every run; C5 diagnostics are logged at every checkpoint.

### Setting D — Crafter (GPU)
```bash
scripts/run/crafter.sh dreamer                      # online DreamerV3 run -> data/crafter (offline data; >= 1.05M steps)
scripts/run/crafter.sh debug && scripts/run/crafter.sh pilot
scripts/run/crafter.sh gate                         # pre-registered: run the grids only on PILOT PASS
scripts/run/crafter.sh data; scripts/run/crafter.sh capacity; scripts/run/crafter.sh horizon   # D1, D2, D4
scripts/run/crafter.sh grid                         # joint N x size x H (optional)
scripts/run/crafter.sh analyze
```

**What the paper reports** are the exploratory `*_small` sweeps (3000 actor-critic updates, `actor_lr` 1e-5, dense
evaluation; see each config's header), not the grids above.
- **Results without running anything:** `crafter_results/runs/` holds every run's `metrics.csv`, resolved
  `config.yaml`, `env.json` and `git.txt`. `scripts/crafter_analysis.ipynb` redraws the paper's Crafter figures and
  numbers from it (CPU, numpy / pandas / matplotlib).
- **Dataset and trained world models:** [huggingface.co/datasets/apranav22/wmx](https://huggingface.co/datasets/apranav22/wmx)
  (13.5 GB dataset + 3 GB of world models and π₀). [`CHECKPOINTS.md`](CHECKPOINTS.md) maps each model file to its
  (size, N, seed) and sweeps, and gives the download commands. With them in `data/crafter` and
  `results/models/crafter`, the sweeps below skip world-model training and only run the actor-critic.
- **Rerun:** world-model scans first (they train and cache the models), then the actor-critic sweeps:
  ```bash
  for s in wm_scan_small wm_scan_large wm_scan_m horizon_small data_small capacity_small; do
    py scripts/sweep.py configs/crafter/$s.yaml --workers 1        # or: --slurm --sbatch scripts/slurm/array_gpu.sbatch
  done
  ```
  Environment the runs used: `requirements-crafter.lock`.

### Analysis, figures and tables (CPU; re-run whenever something finishes)
```bash
scripts/run/analyze_all.sh            # study plots, neural reports, SAC references, scaling fits, figures, LaTeX, compute
scripts/run/presentation.sh figures   # Dec 10 presentation figures (missing inputs are drawn as MISSING panels)
scripts/run/status.sh                 # done / failed / started / todo for every sweep
```
`analyze_all.sh` runs, in order: `scripts/scaling.py reference`, `scripts/scaling.py fit` over every analysis
directory that exists, then `plot`, `tables`, `compute`, `status`, all into `results/analysis/scaling/`.

### One experiment, one seed, one configuration
```bash
py scripts/run.py configs/hopper/base.yaml results/runs/manual/hopper_seed0     # a single config, no sweep
py scripts/sweep.py configs/hopper/data.yaml --list                            # pick a run index from the plan
py scripts/sweep.py configs/hopper/data.yaml --index 7                         # run only that one
```
To run a subset of a grid, copy the sweep file and shorten its `grid` lists (keep the original untouched).

### Copy results to a laptop
```bash
rsync -a --exclude 'models/' server:/scratch/$USER/wmx/results/ results/       # then run the analysis locally
```

## 4. Command categories (master prompt §60)

| Stage | Command |
|---|---|
| generate offline datasets | built into each run and cached in `data/` (tabular: in memory; Sokoban, C: `data/<setting>/`; Crafter: `crafter.sh dreamer`) |
| train tabular / CNN / Transformer / ensemble / RSSM models | the first run that needs a model trains and caches it (`results/models/`); later runs reuse it |
| optimise policies in frozen models + evaluate checkpoints | every run (each checkpoint is evaluated in the true env and in the model) |
| data / capacity / horizon scaling | `study.sh e3`, `presentation.sh m4`, `sokoban_cnn.sh pilot`, `continuous.sh hopper data|capacity|horizon`, `crafter.sh data|capacity|horizon` |
| error structure / coverage | `presentation.sh m1|m2`, `study.sh e2`, `sokoban_cnn.sh errors`, `continuous.sh hopper ensemble` |
| perfect-model controls | `frozenlake.sh oracle`, `tabular.sh controls`, `study.sh e1` (oracle condition), `m1_controls` |
| aggregate, fit, held-out prediction, figures, LaTeX | `scripts/run/analyze_all.sh` |
| resume | re-run the same command |
| SLURM manifests / submission | `py scripts/sweep.py SWEEP --manifest M.tsv`; `SLURM=1 scripts/run/...`; `scripts/slurm/chain.sh` |
| tests | `py -m pytest -q` |

## 5. Outputs

| What | Where |
|---|---|
| one run: per-checkpoint metrics (common schema), config, run_id, git hash, env.json, run.json timings | `results/runs/<setting>/<sweep>/<run>/` |
| paired per-episode evaluation returns (neural) | `<run>/evals.npz` |
| cached datasets / world models / π₀ | `data/`, `results/models/` |
| tabular tables + figures | `results/analysis/study/<exp>/`, `results/analysis/presentation/<exp>/` |
| neural tables + figures | `results/analysis/presentation/sokoban/`, `results/analysis/continuous/<env>/`, `results/analysis/crafter/` |
| scaling fits, held-out predictions, normalisation, collapse, paper figures, LaTeX, compute, status | `results/analysis/scaling/` |
| Experiment 0 (read-only) and its audit | `results/analysis/frozenlake/`, `results/analysis/frozenlake_audit/` |

Checkpoint schema (neural): `update, grad_updates, synthetic_transitions, J_true(_se), J_model(_se), d_true, d_model,
gap, gap_increase, improve_true, improve_model, eps_obs_running, running_max_true, drawdown, N, P, P_exact,
ensemble_size, H, gamma, effective_horizon, val_*` + setting-specific diagnostics. Unavailable values are NaN, never 0.

## 6. Troubleshooting

- `bad config: [...]`: a field is missing, unknown or out of range (every field is documented in `src/wmx/config.py`).
- A run waits at the start: it holds the cache lock while another run trains the same model (`--group` avoids it).
- `already holds a run with a different config`: two configurations map to one run directory; fix the sweep file.
- MPS: set `PYTORCH_ENABLE_MPS_FALLBACK=1` or `device: cpu` if an op is missing. OOM: lower `WORKERS` or `batch`.
- Lines marked `VERIFY` are external APIs or values that could not be checked offline (Crafter API, DreamerV3 flags,
  SLURM names, model-size ranges); report them if they fail.

## 7. Repository map

| Path | Contents |
|---|---|
| `src/wmx/exact.py`, `metrics.py` | exact tabular evaluation, policy gradient, best-of-K, gap decomposition, ε*obs, common curve metrics |
| `src/wmx/envs/` | mazes, FrozenLake, Sokoban, Gymnasium vector envs, Crafter |
| `src/wmx/models/` | tabular, grid CNN / Transformer, MLP ensemble, RSSM |
| `src/wmx/policies/` | tabular, actors + imagination actor-critic, PPO, SAC |
| `src/wmx/train/` | one runner per setting (`tabular`, `frozenlake`, `sokoban_wm`, `continuous_wm`, `crafter`, `baselines`) |
| `src/wmx/analysis/` | run summaries, candidate forms, held-out validation, scaling library |
| `scripts/` | `sweep.py`, `run.py`, analysis (`study.py`, `neural_report.py`, `scaling.py`, `fl_audit.py`, `presentation.py`), `run/*.sh`, `slurm/` |
| `configs/` | base config + sweep files per setting; `study/analysis.yaml` (analysis settings); `presentation/` (splits, manifest) |
| `tests/` | unit and end-to-end smoke tests (CPU) |

| Doc | Contents |
|---|---|
| [METHODOLOGY](docs/METHODOLOGY.md) | research question, definitions, every experiment's hypothesis, controls, measurements, confounds |
| [RESEARCH_DECISIONS](docs/RESEARCH_DECISIONS.md) | specified / provisional / to-confirm decisions |
| [IMPLEMENTATION_STATUS](docs/IMPLEMENTATION_STATUS.md) | what is implemented against the master prompt, and what is not |
| [METRICS](docs/METRICS.md) | metric definitions → code |
| [STUDY](docs/STUDY.md), [DECISIONS](docs/DECISIONS.md), [AUDIT](docs/AUDIT.md) | the tabular study E1–E6, its decision log, the Experiment 0 audit |
| [PRESENTATION_RUNBOOK](docs/PRESENTATION_RUNBOOK.md) | the Dec 10 presentation subset and schedule |
| `AGENTS.md` | instructions for an automated agent reproducing the project |
