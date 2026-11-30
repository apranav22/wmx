"""Does longer behaviour cloning fix pi0? (docs/LOG.md, 2026-11-26, pi0 diagnostic, next step 1)

Trains a fresh pi0 on a finished run's cached, frozen world model with the run's exact BC objective (same loss,
bc_lr, batch, bc_action_eps), and at each step count in --steps reports what decides whether pi0 is a usable d = 0
reference: its learned spread, its BC loss on training and held-out data, and its real-env return with sampled
actions (what every curve's d = 0 point uses) and with its mean action. Nothing is written to the run or the model
cache; the cached pi0 is untouched.

    python scripts/diag_bc.py results/runs/mujoco/bench/arch=ensemble_seed=0 [--steps 20000 50000 100000]

Reading it: if the sampled return climbs toward the data's (the `data` line of diag_pi0.py, 11,620 on HalfCheetah
medium) while the held-out loss keeps falling, pi0 was undertrained: raise bc_steps. If the spread stays ~0.5 and the
sampled return stays far below the mean-action return, longer BC doesn't help, and narrowing pi0 becomes a change to
the reference policy (Pranav's decision; tell Arnav, since Crafter uses the same pi0 recipe and d* is compared across
tasks).
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Independent, Normal

import yaml

from wmx.config import make_config
from wmx.data.replay import SequenceSampler, load_dataset, select_budget
from wmx.policies.actor_critic import GaussianActor
from wmx.train.imagination import evaluate_real, load_or_train
from wmx.train.vector import WM_FIELDS, build, make_env
from wmx.utils import get_device

def load_run_config(run_dir: Path):
    """The run's saved config, with any field added to configs/mujoco/base.yaml after the run was made taken from there
    (e.g. early_checkpoints, which none of the model-relevant fields depend on). Prints what was filled in."""
    raw = yaml.safe_load((run_dir / "config.yaml").read_text())
    base = yaml.safe_load(Path("configs/mujoco/base.yaml").read_text())
    missing = {k: v for k, v in base.items() if k not in raw and k != "base"}
    if missing:
        print(f"config: filled from configs/mujoco/base.yaml (newer than the run): {sorted(missing)}", flush=True)
    return make_config({**missing, **raw})


ap = argparse.ArgumentParser()
ap.add_argument("run_dir", type=Path)
ap.add_argument("--steps", type=int, nargs="+", default=[20000, 50000, 100000])
ap.add_argument("--episodes", type=int, default=5)
ap.add_argument("--device", default=None, help="override the run's device (default: the run's, auto = cuda if seen)")
args = ap.parse_args()
torch.set_num_threads(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
cfg = load_run_config(args.run_dir)
rng, device = np.random.default_rng(cfg.seed), get_device(args.device or cfg.device)

ds = load_dataset(cfg.data_dir)                                    # same selection as vector.run
env = make_env(cfg, cfg.seed)
train_eps, hold_eps = select_budget(ds, cfg.N, rng, cfg.holdout)
obs = np.concatenate([ds["obs"][s:e] for s, e in train_eps])
mean, std = torch.as_tensor(obs.mean(0)), torch.as_tensor(obs.std(0) + 1e-6)
train_s = SequenceSampler(ds, train_eps, cfg.seq_len, None)
hold_s = SequenceSampler(ds, hold_eps, cfg.seq_len, None)
model, _ = build(cfg, env.obs_dim, env.act_dim, mean, std)
cached = GaussianActor(model.state_dim, cfg.ac_hidden, env.act_dim, cfg.pi0_eps, cfg.max_std)
model, _ = load_or_train(cfg, WM_FIELDS, model.to(device), cached.to(device), train_s,
                         np.random.default_rng([cfg.seed, 1]), device)   # cached: loads the frozen world model

torch.manual_seed(cfg.seed)
pi = GaussianActor(model.state_dim, cfg.ac_hidden, env.act_dim, cfg.pi0_eps, cfg.max_std).to(device)
opt = torch.optim.Adam(pi.parameters(), lr=cfg.bc_lr, eps=1e-5)       # as imagination.behavior_cloning
eps = getattr(cfg, "bc_action_eps", None)


def nll_and_std(sampler: SequenceSampler, batches: int = 20) -> tuple[float, float]:
    r = np.random.default_rng(123)                                     # same batches every time: comparable
    losses, scales = [], []
    with torch.no_grad():
        for _ in range(batches):
            b = sampler.sample(cfg.batch, r, device)
            s = model.filter(b)
            losses.append(-pi.log_prob_data(s, b["action"].flatten(0, 1), eps).mean().item())
            scales.append(pi(s).base_dist.scale.mean().item())
    return float(np.mean(losses)), float(np.mean(scales))


seeds = [int(x) for x in np.random.default_rng([cfg.seed, 9]).integers(2**31, size=args.episodes)]
mk = lambda s: make_env(cfg, s)
mean_pol = lambda s: Independent(Normal(pi(s).base_dist.loc, torch.full_like(pi(s).base_dist.loc, 1e-4)), 1)
print(f"{cfg.arch}: bc_lr {cfg.bc_lr}, batch {cfg.batch}x{cfg.seq_len}, run's bc_steps {cfg.bc_steps}, "
      f"device {device}, {args.episodes} eval episodes per point", flush=True)
print(f"{'steps':>7} {'std':>6} {'train NLL':>10} {'held-out NLL':>13} {'sampled return':>18} {'mean-action return':>20}"
      f" {'min':>5}", flush=True)
done, t0 = 0, time.time()
for target in sorted(args.steps):
    pi.train()
    for _ in range(target - done):
        b = train_s.sample(cfg.batch, rng, device)
        with torch.no_grad():
            s = model.filter(b)
        loss = -pi.log_prob_data(s, b["action"].flatten(0, 1), eps).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    done = target
    pi.eval()
    tr, sc = nll_and_std(train_s)
    ho, _ = nll_and_std(hold_s)
    with torch.no_grad():
        smp = evaluate_real(model, pi, pi, mk, seeds, cfg.delta_quantiles, device)
        grd = evaluate_real(model, mean_pol, pi, mk, seeds, cfg.delta_quantiles, device)
    print(f"{target:>7} {sc:>6.3f} {tr:>10.3f} {ho:>13.3f} {smp['true_return']:>10.1f} +-{smp['true_return_se']:>6.1f}"
          f" {grd['true_return']:>12.1f} +-{grd['true_return_se']:>6.1f} {(time.time() - t0) / 60:>5.0f}", flush=True)
