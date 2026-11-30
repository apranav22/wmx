# AGENTS.md — instructions for an agent reproducing this project

You are reproducing the experiments of **"How Far Can You Trust a Dream? Scaling Laws for World-Model Exploitation"**
(Arnav Verma, NYU Courant) for evaluation.

**What reproduction means here:**
1. Install the project and pass the tests.
2. Run every experiment with the committed configs.
3. Regenerate every analysis table and figure.
4. Report what you observed.

Background is in `README.md` and `docs/` (the tabular study: `docs/STUDY.md`). The exact run order is in
`docs/RUNNING.md`.

There are two groups of results:
- **The exact tabular study (CPU, current priority).** It has two parts:
  - **exploratory-study-0:** infrastructure and controls;
  - **study E1–E6:** reproduction, mechanism, data scaling, horizon and bounds, functional forms, transfer.
- **The neural tasks 1–6 (mostly GPU):** FrozenLake, Crafter, MuJoCo, Sokoban, ablations, analysis.

---

## 1. Ground rules

1. **Do not modify source code or configs** (`src/`, `configs/`, `scripts/`, `tests/`). The committed values are the
   author's choices, including those marked `TODO(Arnav)`. Only change what this file explicitly allows:
   - environment variables (`WORKERS`, `SLURM`, `EXTRA`, `N_COLLECT`, `EPS`, `SIF`)
   - the SLURM `#SBATCH` header lines
   - `device`, only if the hardware forces it

   If something cannot run without a code change, **stop and report it**: the exact command, the full error, and the
   file and line.
2. **Tests gate everything.** If `pytest` fails, do not run any experiment. Report the failing tests.
3. **Run commands from the repository root**, through the scripts in `scripts/run/`. They wrap
   `scripts/sweep.py` (running) and the analysis scripts with the right configs.
4. **Everything is resumable.** A finished run has a `done` file and is skipped. After a crash, timeout or reboot, re-run
   the same command. Never delete:
   - `results/`
   - `results/models/` (cached world models shared between runs)
   - `data/`
5. **Do not commit, push, or open pull requests.** Do not upload results anywhere.
6. Run long commands inside `tmux` or `nohup`, and keep the logs (section 7).
7. Lines marked `# VERIFY:` are values or external APIs the author could not check offline. Examples:
   - Minari dataset ids, the gym-pusht internals and the DreamerV3 CLI flags;
   - the tabular study's `lr`.
   
   If one fails, report it.
8. **A run that raises an integrity error is a result, not something to fix.** Report it (section 5).

## 2. Hardware and software

| Part | Needs | Rough cost (estimates, not measurements) |
|---|---|---|
| Setup + tests | any Linux/macOS machine, Python 3.11, internet | ~10 min |
| exploratory-study-0 | CPU only | ~400 runs; minutes on 64 cores |
| Study E1–E6 | CPU only; more cores is faster | ~4,600 runs of seconds each; under ~1 h on 64 cores (unmeasured: profile the debug sweeps) |
| FrozenLake (Task 1) | CPU only | ~1,650 runs × ~1 min; ~30–60 min on 64 cores |
| Crafter (Task 2) | CUDA GPU (H100-class), ~15 GB disk | DreamerV3 data run ~1 day; pilot ~1 day; grid of 240 runs = many GPU-days (SLURM recommended) |
| MuJoCo (Task 3) | CUDA GPU, internet (Minari) | ~200 runs × 4–12 h |
| Sokoban (Task 4) | CUDA GPU with bf16, internet (Hugging Face) | ~40 runs × 2–8 h |
| Ablations (Task 5) | CUDA GPU | ~60 runs × 4–12 h, plus SAC/PPO policies |
| Analysis (Task 6) | CPU | minutes |

The OS must be Linux (or macOS for CPU-only parts). You need `python3.11`, `poetry`, `git`, and `tmux` (recommended).

## 3. Setup

```bash
# Linux example; on macOS use brew for python@3.11 and pipx
sudo apt install -y python3.11 python3.11-venv git tmux pipx && pipx install poetry && pipx ensurepath
git clone https://github.com/namesarnav/wmx.git && cd wmx
scripts/run/setup.sh        # poetry env (3.11) + lock + install + pytest
```

`setup.sh` must end with all tests passing (`N passed`, no failures). Skipped tests are acceptable only if `crafter`
could not be imported; report them.

**On a server without root, or with a file-count quota, use Apptainer** (docs/RUNNING.md §1). This applies to NYU Courant compute servers.
- Clone the repo onto a disk without the file-count limit (Courant: `/scratch/$USER`).
- Run `export SIF=$PWD/env/wmx.sif` before `scripts/run/setup.sh`.
- Keep it exported for every later command. All `scripts/run/*.sh` then run inside the container.
- These are environment variables, so section 1 allows them.

Below, `py` means the project's Python:
- with Apptainer: `py() { apptainer exec --bind $PWD $SIF env/venv/bin/python "$@"; }`;
- otherwise: `py() { poetry run python "$@"; }`.

If you have a GPU, check that torch sees it: `py -c "import torch; print(torch.cuda.is_available())"`.

## 4. What to run

Run these tiers in order. Do as many as your compute budget allows, and say in your report which tiers you completed.

### Tier 1 — exact tabular study (required; CPU)
These are the project's main results, and they need only a CPU.

```bash
py -m pytest -q tests/test_exact.py tests/test_study.py           # gate for this tier

# 1a exploratory-study-0: oracle / fixed-policy / learned-model controls
scripts/run/tabular.sh debug              # model given the true reward and hazards
scripts/run/tabular.sh debug_learned      # reward and termination learned from data
scripts/run/tabular.sh controls           # 3 conditions x 6 N x 20 seeds (learned reward and termination)

# 1b study E1-E6, debug sweeps first (minutes), then the final sweeps
scripts/run/study.sh all debug
scripts/run/study.sh all                  # e1, e2, e3, e4, e5 (analysis of e1+e3+e4), e6, in that order
```
To run one experiment: `scripts/run/study.sh eN` (or `eN debug`). E5 has no runs of its own, so it must come after
E1, E3 and E4.

**Profiling (report it):**
```bash
py -c "import json,glob,statistics as s; t=[json.load(open(f)) for f in glob.glob('results/runs/study/e3_debug/*/run.json')]; print({k: round(s.mean(x[k] for x in t),2) for k in ('setup_s','optimise_s','evaluate_s')}, len(t))"
```

**Progress:** `py scripts/sweep.py configs/study/e3.yaml --list | grep -c done`.

**Regenerating the analysis only:**
- `py scripts/study.py analyze eN configs/study/<sweeps...>`, then `py scripts/study.py plot eN`.
- The sweeps for each experiment are listed in `scripts/study.py`'s header.

### Tier 2 — FrozenLake in full + its analysis (required; CPU)
```bash
scripts/run/frozenlake.sh all       # n_sweep, fill_ablation, safe_horizon, planning
scripts/run/analysis.sh frozenlake
```
Do **not** run `frozenlake.sh tune` and edit `lr`; the committed `lr` is the author's.

### Tier 3 — GPU smoke tests (~1 h)
```bash
scripts/run/frozenlake.sh debug
scripts/run/mujoco.sh data          # downloads Minari datasets -> data/*-medium
scripts/run/mujoco.sh debug
scripts/run/sokoban.sh debug        # downloads Qwen2.5-0.5B once
```
Crafter's smoke test (`scripts/run/crafter.sh debug`) needs `data/crafter`, which comes from Tier 4a. If you skip Tier 4a,
skip it too.

### Tier 4 — GPU experiments (as budget allows; this order respects the dependencies)
```bash
# 4a Crafter
scripts/run/crafter.sh dreamer      # online DreamerV3 run -> data/crafter (needs >= 1,000,000 steps)
scripts/run/crafter.sh pilot
scripts/run/crafter.sh gate         # prints PILOT PASS or PILOT FAIL
scripts/run/crafter.sh grid         # ONLY if the gate printed PILOT PASS
scripts/run/crafter.sh iql
# 4b MuJoCo (data from Tier 3)
scripts/run/mujoco.sh sac
scripts/run/mujoco.sh iql
scripts/run/mujoco.sh arch
scripts/run/mujoco.sh cem           # after arch (reuses its cached models)
scripts/run/mujoco.sh mopo
# 4c Sokoban
scripts/run/sokoban.sh all
# 4d Ablations (after 4b `sac`, which provides the Hopper behaviour policy)
scripts/run/ablations.sh policies
scripts/run/ablations.sh data
scripts/run/ablations.sh sticky
scripts/run/ablations.sh termination
scripts/run/ablations.sh cartpole
scripts/run/ablations.sh pusht
# 4e Analysis of everything that finished (skips sweeps that have no results)
scripts/run/analysis.sh all
```

**The Crafter pilot gate is pre-registered.** If it prints `PILOT FAIL`:
- do not run the grid
- report the per-seed lines it printed
- continue with the other tasks

### Parallelism and clusters
- **One machine:**
  - `WORKERS=K scripts/run/<task>.sh <exp>` runs K experiments at once.
  - CPU sweeps default to every core; GPU sweeps default to one run per GPU.
  - Several workers per GPU are possible but risk running out of memory.
- **SLURM:**
  1. Fill in the account and partition lines in `scripts/slurm/array.sbatch` and `scripts/slurm/array_gpu.sbatch`
     (marked `VERIFY`).
  2. Prefix commands with `SLURM=1`, e.g. `SLURM=1 EXTRA="--max-concurrent 20" scripts/run/crafter.sh grid`.
  3. For the Crafter grid, raise `#SBATCH --time` so it covers 3 runs per task.
- **Progress:** `py scripts/sweep.py configs/<task>/<sweep>.yaml --list` (`done` / `todo` per run).

## 5. Checks to make while running

These mirror the author's "bug signal" list (`docs/EXPERIMENTS.md`, `docs/STUDY.md`). Report each one; do not try to
fix it.

### Exact tabular study (Tier 1)
| Where | Check |
|---|---|
| every tabular run | ends with `done`. These messages are failed integrity checks; report the run and the message: `frozen world model or pi0 changed`, `a checkpoint beats the true optimum`, `gap decomposition off by …`, `oracle: true and imagined returns differ`, `was made from a different model or pi0` |
| exploratory-study-0 `debug` | oracle `final_gap` = 0. Learned-model `final_gap` < 0 at both N (pessimistic), `eps_obs` = 0. Read `results/analysis/exploratory-study-0/debug/cells.csv`. |
| exploratory-study-0 `debug_learned` | author observed, learned condition: `gap0` ≈ 0.002 (N=500) and ≈ 0.001 (N=5000); `final_improve_true` ≈ −0.38 and ≈ −0.32; `final_gap` ≈ +0.57 and ≈ +0.44; `eps_obs` > 0. Oracle `final_improve_true` ≈ +0.039. |
| exploratory-study-0 `controls` | same pattern as `debug_learned` across N; `gap0` of the fixed policy shrinks with N |
| study E1 | oracle `final_gap` = 0. Learned runs: the share of `meaningful` and the counts of `identified` / `censored` peaks (`results/analysis/study/e1/peak_status.csv`) |
| study E2 | injection with `inject_mag` = 0 gives the same returns for both signs. `fig5_route_vs_pressure.png`: whether route-B use rises with d |
| study E3 | `fits.csv`: the selected form (`chosen`) per metric and environment, its held-out `abs_err` and interval `covered` share, and the share of failed fits |
| study E4 | `scripts/study.py analyze e4` must **not** print `WARNING: bound violated`; report `bound_ok` false counts from `runs.csv` if it does |
| study E5 | `extrapolation.csv`: the median held-out RMSE per form |
| study E6 | `heldout_envs.csv`: the median `abs_err` per option (shared / env_specific / shared_exponent / baseline_last). `matched.csv`: whether `bok_ties` = 1 (otherwise the analytic best-of-K KL is not valid) |
| any `lr` VERIFY | in each debug figure (`results/analysis/study/e1/fig2_returns_vs_step.png`), say whether the learned-model true return peaks and then falls within the run, or stays flat |

### Neural tasks (Tiers 2–4)
| Where | Check |
|---|---|
| every run | it ends by writing `done`; a run that raises `frozen world model or pi0 changed` or `evaluation did not step the real environment` is a failed integrity check — report it |
| every curve | `d_imag` and `d_real` are ~0 at the first row (step 0 / K = 1 / 0 planner iterations) and finite afterwards |
| FrozenLake n_sweep | imagined return keeps rising, true return rises, peaks, then falls; the author's prior: d* ≈ 0.21 at N = 2000, ≈ 0.28 at N = 10000 |
| Crafter | `scripts/run/crafter.sh gate` result |
| MuJoCo | `holdout_error` (in `metrics.csv`) decreases with N and model size |
| Sokoban | `invalid_frac` (share of unparseable model outputs) is small at the first row |

To inspect one neural run, use `py scripts/plot_run.py <run_dir> d_real`, which writes `curve_d_real.png` in that run
directory.

## 6. Where outputs are

| What | Where |
|---|---|
| tabular runs: `metrics.csv`, `checkpoints.npz` (every policy, frozen model, data), `run.json` (seeds, timings), `local.npz` (E2) | `results/runs/{exploratory-study-0,study}/<sweep>/<run>/` |
| exploratory-study-0 tables + figures | `results/analysis/exploratory-study-0/<sweep>/` (`cells.csv`, `curves.png`, `summary.png`) |
| study E1–E6 tables + figures | `results/analysis/study/<exp>/` (`runs.csv`, `cells.csv`, experiment CSVs, `fig*.png` with `.json` provenance) |
| neural per-run metrics (one row per checkpoint) | `results/runs/<task>/<sweep>/<run>/metrics.csv` + `config.yaml`, `git.txt` |
| baselines (IQL, SAC, PPO) | `results/baselines/...` |
| cached world models / π₀ | `results/models/...` |
| neural analysis tables + figures | `results/analysis/<task>/<sweep>/*.csv, *.png` |
| SLURM logs | `results/slurm/` |

Study figures, one numbered set per experiment (the questions are in `docs/STUDY.md`):
- **E1:** returns vs d and vs step, gap vs d, per-seed ε_obs, oracle comparison, ceiling.
- **E2:** topology, coverage, TV, signed contribution maps, route vs pressure, route switches, severity vs coverage and
  vs injection.
- **E3:** curves by N, ε_obs / gap / peak / d_peak / prevalence / model error vs N, fits with held-out predictions,
  form comparison, residuals.
- **E4:** certified vs observed (h, δ) plane, error vs bound, tightness, severity vs h, certification vs N, error
  measures, within-N, fixed-policy re-evaluation.
- **E5:** forms and early fits, predicted vs observed peak and d_peak, parameters vs N, unseen-N curves, failures,
  progress measures.
- **E6:** distributions, per-environment scaling, exponent spread, held-out predictions, optimizers at matched imagined
  return, examples, structure.

Neural main figures, one per research question:
- Q1: `q1_forms.png`
- Q2: `q2_scaling.png` and `q2_extrapolation.csv`
- Q3: `q3_safe_horizon.png`
- Q4: `q4_mechanisms.png`
- Supporting: `arch_*.png`, `mopo.png`, `disagreement.png`

## 7. Logs

Save the output of every command, for example:
```bash
mkdir -p logs && scripts/run/study.sh all 2>&1 | tee logs/study_all.log
```

## 8. Report to produce

Write `REPRODUCTION_REPORT.md` in the repository root with:
1. **Environment:**
   - OS, CPU and GPU models, CUDA version
   - `py --version`
   - `git rev-parse HEAD`
   - `poetry show torch gymnasium minari transformers crafter` (or the container's `pip list` for these)
2. **Tests:** the final `pytest` summary line of `setup.sh` and of the Tier 1 gate.
3. **Tiers completed**, with the commands run and their wall-clock time.
4. **For each sweep:** runs done / total (from `--list`), and any failed runs with their error.
5. **Section 5 checks:** pass or fail for each, with numbers:
   - **Tabular:**
     - the exploratory-study-0 `cells.csv` rows;
     - the profiling line;
     - E1 peak-status counts;
     - E3 selected forms with held-out errors and coverage;
     - E4 bound check;
     - E5 median held-out RMSE per form;
     - E6 median errors per option.
   - **Neural:**
     - d* and the peak for the FrozenLake N sweep, from `results/analysis/frozenlake/n_sweep/q2_cells.csv`;
     - the pilot gate output.
6. **Paths of the generated figures and tables,** with one paragraph per study experiment (E1–E6) and per neural
   question (Q1–Q4) describing what the figure shows.
7. **Deviations:**
   - anything you had to change (only what section 1 allows);
   - every `VERIFY` that failed;
   - anything you could not run, with the reason.

## 9. If something goes wrong

1. Check `docs/TROUBLESHOOTING.md` first. It covers config errors, MPS vs CUDA, cache-lock waits, out-of-memory errors,
   Minari ids, Push-T and Qwen memory.
2. Out of memory: re-run with a lower `WORKERS`.
3. A dataset or model download fails: retry once, then report it.
4. Interrupted: re-run the same command; finished runs are skipped.
5. A tabular run was interrupted after `checkpoints.npz` was written: re-running re-evaluates the saved checkpoints
   without re-optimising.
