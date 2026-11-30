# Dreamer on Crafter

The Crafter arm: DreamerV3 world models frozen at several data budgets; policies trained in imagination only.
DreamerV3 is vendored, with four small patches, in `third_party/dreamerv3_torch/`
(NM512/dreamerv3-torch, MIT; see its `UPSTREAM.md`). Nothing here edits it.

| File | What it does |
|---|---|
| `configs.yaml` | Overlays on the vendored configs: `crafter_ours`, sizes `size_xs/s/m/l`, `smoke`, `burst` |
| `common.py` | Config loading (vendored + ours + `--key value` overrides), Crafter env, Crafter score |
| `train_online.py` | Part (a): stock online Dreamer + Crafter score logging. Its `train_eps/` is the offline dataset |
| `frozen.py` | Part (b): frozen WM, BC π₀, imagination-only actor-critic, `curve.csv` + plot. Resumes |
| `bench.py` | Update rates and GPU-hour estimates per size / batch / precision |
| `summarize.py` | Compact table from a run's `metrics.jsonl` |
| `smoke.sh` | End-to-end check on CPU (~15 min) |
| `slurm/` | Burst job scripts: `bench`, `online`, `frozen`; `submit_cell.sh` |

## Environment
Python 3.11, separate from wmx's 3.13 project: crafter and gym 0.26 need `numpy<2`.
```bash
uv venv --python 3.11 /scratch/$USER/dreamer-venv && source /scratch/$USER/dreamer-venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # or .../whl/cpu
uv pip install -r experiments/dreamer/requirements.txt
```

## Burst (NYU cloud bursting, OOD only)
Account `csci_ga_3033_125-2026fa`, partition `c12m85-a100-1` (1× A100 40 GB, 12 CPU, 85 GB). The budget is
300 GPU-hours. **Instances whose GPU is idle for 20 min are shut down.** So:
- do setup on a CPU partition (`interactive`, `n2c48m24`);
- the `burst` block evaluates rarely and briefly;
- `online` and `frozen` resume from their checkpoints, and their jobs requeue.

Code in `/scratch/$USER/wmx`, runs in `/scratch/$USER/runs` (`mkdir -p /scratch/$USER/runs/slurm` once). From
`experiments/dreamer/slurm/`:
```bash
sbatch bench.sbatch                               # ~20 min: rates + GPU-hour estimates -> runs/bench.jsonl
SIZE=size_s STEPS=1.1e6 sbatch online.sbatch      # part (a): collect the dataset; resubmit to resume
bash submit_cell.sh 50000 size_s 15 "0 1 2"       # part (b): one WM/pi_0 job, then one job per seed
```

## Part (b) details
- **Data.** A 50K-transition held-out set (`--heldout`) is set aside first. Training subsets are prefixes of
  one fixed shuffle (`--data_seed`), so they are nested and keep the same behavior mix at every N.
- **Caching.** `wm.pt` / `pi0.pt` live in `--wm_dir`, so runs over H, `--kl_coef` and seeds share one frozen model.
  `--stop_after_bc` trains only those.
- **Budget per cell.** 20K WM + 5K BC + 1K critic warm-up + 40K actor-critic updates; `bench.py` converts this to
  GPU-hours.
- **Outputs in `--out`.**
  - `log.jsonl` (WM / BC / eval rows).
  - `curve.csv`: one row per checkpoint with updates, d, kl_per_step, J, Ĵ, crafter_score, onestep_kl_mean/p95,
    reward_err, dv_abs, dv_signed.
  - `evals.jsonl` (per-achievement success), `curve.png`, `latest_ac.pt`.

Definitions:
- `d = sqrt(mean_episodes Σ_t KL(π(·|z_t) ‖ π₀(·|z_t)))` along real eval trajectories (posterior z_t).
- `J`: real return over at most T steps from reset.
- `Ĵ`: from the first posterior state, T imagined steps under π, Σ_k r̂_k · Π_{j<k} cont_j.
- One-step model error on the policy's own real states: KL(posterior_t ‖ prior_t), and |r̂(prior_t) − r_t|.
- Value-weighted error: `dv = V(prior_t) − V(posterior_t)` with the current critic. Positive means the model is
  optimistic, the same-error experiment's predictor of collapse.
