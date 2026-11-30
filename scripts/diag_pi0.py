"""Diagnose a finished vector run's frozen pi0 and world model (loads the cached model; trains nothing).

    python scripts/diag_pi0.py results/runs/mujoco/bench/arch=ensemble_seed=0 [--episodes 5]

Prints, for the run's training data, pi0 and model:
  data       mean/min/max return of complete training episodes (what BC imitates)
  pi0 std    mean learned action std (pre-tanh) on dataset states
  real       pi0's real-env return with sampled actions (as logged) and with its mean action
  reward     model's predicted reward vs the dataset reward on real training transitions (reward-head bias)
  imagined   per-step reward along pi0's imagined rollouts from the logged start states (fantasy check)
"""
import argparse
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
from wmx.utils import get_device, guard_step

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
ap.add_argument("--episodes", type=int, default=5)
ap.add_argument("--temperatures", type=float, nargs="*", default=[],
                help="also report the sampled real return of THIS run's pi0 at each temperature (e.g. 0.3 0.2 0.15 0.1)")
args = ap.parse_args()
cfg = load_run_config(args.run_dir)
rng, device = np.random.default_rng(cfg.seed), get_device(cfg.device)

ds = load_dataset(cfg.data_dir)                                    # same selection as vector.run
env = make_env(cfg, cfg.seed)
train_eps, _ = select_budget(ds, cfg.N, rng, cfg.holdout)
obs = np.concatenate([ds["obs"][s:e] for s, e in train_eps])
mean, std = torch.as_tensor(obs.mean(0)), torch.as_tensor(obs.std(0) + 1e-6)
sampler = SequenceSampler(ds, train_eps, cfg.seq_len, None)
model, _ = build(cfg, env.obs_dim, env.act_dim, mean, std)
pi0 = GaussianActor(model.state_dim, cfg.ac_hidden, env.act_dim, cfg.pi0_eps, cfg.max_std)
model, pi0 = load_or_train(cfg, WM_FIELDS, model.to(device), pi0.to(device), sampler,
                           np.random.default_rng([cfg.seed, 1]), device)   # cached: loads, does not retrain

starts = np.flatnonzero(ds["is_first"])
end_of = dict(zip(starts.tolist(), np.append(starts[1:], len(ds["is_first"])).tolist()))
rets = [float(ds["reward"][s + 1:e].sum()) for s, e in train_eps if end_of[s] == e]
print(f"data      {len(rets)} complete training episodes: return mean {np.mean(rets):.1f}, "
      f"min {np.min(rets):.1f}, max {np.max(rets):.1f}, length {np.mean([e - s - 1 for s, e in train_eps]):.0f}")

r_hat, r_true, scales = [], [], []
with torch.no_grad():
    for _ in range(20):
        b = sampler.sample(64, rng, device)
        s = model.filter(b)
        scales.append(pi0(s).base_dist.scale.mean().item())
        B, T = b["obs"].shape[:2]
        st = model.init_state(B, device)
        for t in range(T):                                          # reward the model predicts on real transitions
            st, _, rh = model.observe_step(st, b["prev_action"][:, t], b["obs"][:, t], b["is_first"][:, t].float())
            if t > 0:
                r_hat.append(rh)
                r_true.append(b["reward"][:, t])
print(f"pi0 std   mean {np.mean(scales):.3f} (pre-tanh; min {cfg.pi0_eps}, max {cfg.max_std})")
rh, rt = torch.cat(r_hat), torch.cat(r_true)
print(f"reward    on real data: predicted mean {rh.mean():.3f}, true mean {rt.mean():.3f}, "
      f"mean |error| {(rh - rt).abs().mean():.3f}")

seeds = [int(x) for x in rng.integers(2**31, size=args.episodes)]
mk = lambda s: make_env(cfg, s)
sampled = evaluate_real(model, pi0, pi0, mk, seeds, cfg.delta_quantiles, device)
mean_pol = lambda s: Independent(Normal(pi0(s).base_dist.loc, torch.full_like(pi0(s).base_dist.loc, 1e-4)), 1)
greedy = evaluate_real(model, mean_pol, pi0, mk, seeds, cfg.delta_quantiles, device)
print(f"real      pi0 return over {args.episodes} episodes: sampled {sampled['true_return']:.1f} "
      f"+- {sampled['true_return_se']:.1f}, mean action {greedy['true_return']:.1f} +- {greedy['true_return_se']:.1f}")

o0 = torch.as_tensor(np.asarray(ds["obs"][[s for s, _ in train_eps[: cfg.imag_starts]]]), device=device)
n = len(o0)
with torch.no_grad():
    s = model.observe_step(model.init_state(n, device), torch.zeros(n, env.act_dim, device=device), o0,
                           torch.ones(n, device=device))[0]
    w, per_step = torch.ones(n, device=device), []
    for t in range(cfg.episode_length):
        s, r, c = model.step(s, pi0.to_vec(pi0(s).sample()))
        s, r, c, _ = guard_step(model, s, r, c)
        per_step.append((w * r).mean().item())
        w = w * c
ps = np.array(per_step)
print("imagined  pi0 reward per step in the model, by segment of the episode: " +
      ", ".join(f"t{a}-{a + 99}: {ps[a:a + 100].mean():.2f}" for a in range(0, len(ps), 200)) +
      f"  (data mean per step {rt.mean():.2f})")

for tau in args.temperatures:                                       # same pi0, same seeds, narrower sampling
    pi0.temperature = tau
    r = evaluate_real(model, pi0, pi0, mk, seeds, cfg.delta_quantiles, device)
    print(f"tau {tau:<5g} sampled return {r['true_return']:.1f} +- {r['true_return_se']:.1f}  "
          f"({100 * r['true_return'] / greedy['true_return']:.0f}% of mean action)")
pi0.temperature = 1.0
