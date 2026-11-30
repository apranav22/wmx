"""How much should pi0 be sharpened, per environment? (docs/LOG.md, 2026-11-30)

BC fits pi0 with a spread of ~0.5 (pre-tanh), and its sampled actions score far below its own mean action (HalfCheetah:
927 vs 9,430), so every curve would start from a near-random policy. `pi0_temperature` scales pi0's spread after BC.
This script picks it: for each environment it fits pi0 exactly as a MuJoCo run does with the ensemble model (BC on
normalized observations, the run's recipe and budget), then measures real return with sampled actions at each
temperature, with the mean action, and the data's own episode return. No world model is trained: for the ensemble,
pi0's input is the normalized observation, which does not depend on the model's weights. CPU only.

    python scripts/diag_temperature.py [--envs halfcheetah hopper walker2d] [--seeds 0 1 2]
                                       [--temperatures 1 0.6 0.4 0.25 0.15] [--episodes 5]

Suggested temperature: the largest one (least sharpening) whose sampled return reaches 90% of the mean-action return,
averaged over BC seeds (single BC runs vary a lot). It is a suggestion; the choice is Pranav's.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.distributions import Independent, Normal

from wmx.config import make_config
from wmx.data.replay import SequenceSampler, load_dataset, select_budget
from wmx.policies.actor_critic import GaussianActor
from wmx.train.imagination import behavior_cloning, evaluate_real
from wmx.train.vector import build, make_env
from wmx.utils import get_device, seed_everything

ENVS = {"halfcheetah": "HalfCheetah-v5", "hopper": "Hopper-v5", "walker2d": "Walker2d-v5"}
ap = argparse.ArgumentParser()
ap.add_argument("--envs", nargs="+", default=list(ENVS), choices=list(ENVS))
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--temperatures", type=float, nargs="+", default=[1.0, 0.6, 0.4, 0.25, 0.15])
ap.add_argument("--episodes", type=int, default=5)
ap.add_argument("--N", type=int, default=None, help="training transitions (default: base.yaml's N)")
args = ap.parse_args()
torch.set_num_threads(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
base = yaml.safe_load(Path("configs/mujoco/base.yaml").read_text())
device = get_device("cpu")
temps = sorted(args.temperatures, reverse=True)

for name in args.envs:
    res = {t: [] for t in temps} | {"mean": [], "std": []}
    data_ret = None
    for seed in args.seeds:
        # the run's pi0 recipe; a tiny single-member ensemble stands in for the model (its filter is norm(obs))
        cfg = make_config({**base, "env_id": ENVS[name], "data_dir": f"data/{name}-medium", "seed": seed,
                           "arch": "ensemble", "params": 5000, "members": 1, "device": "cpu",
                           **({"N": args.N} if args.N else {})})
        rng = np.random.default_rng(cfg.seed)
        ds = load_dataset(cfg.data_dir)
        env = make_env(cfg, cfg.seed)
        train_eps, _ = select_budget(ds, cfg.N, rng, cfg.holdout)
        obs = np.concatenate([ds["obs"][s:e] for s, e in train_eps])
        mean, std = torch.as_tensor(obs.mean(0)), torch.as_tensor(obs.std(0) + 1e-6)
        if data_ret is None:
            starts = np.flatnonzero(ds["is_first"])
            end_of = dict(zip(starts.tolist(), np.append(starts[1:], len(ds["is_first"])).tolist()))
            data_ret = np.mean([ds["reward"][s + 1:e].sum() for s, e in train_eps if end_of[s] == e])
        model, _ = build(cfg, env.obs_dim, env.act_dim, mean, std)
        model = model.to(device).requires_grad_(False).eval()
        seed_everything(cfg.seed)
        pi0 = GaussianActor(model.state_dim, cfg.ac_hidden, env.act_dim, cfg.pi0_eps, cfg.max_std).to(device)
        behavior_cloning(model, pi0, SequenceSampler(ds, train_eps, cfg.seq_len, None), cfg,
                         np.random.default_rng([cfg.seed, 1]), device)
        pi0.requires_grad_(False).eval()
        b = SequenceSampler(ds, train_eps, cfg.seq_len, None).sample(64, np.random.default_rng(7), device)
        res["std"].append(pi0(model.filter(b)).base_dist.scale.mean().item())
        seeds = [int(x) for x in np.random.default_rng([seed, 9]).integers(2**31, size=args.episodes)]
        mk = lambda s: make_env(cfg, s)
        with torch.no_grad():
            for t in temps:
                pi0.temperature = t
                res[t].append(evaluate_real(model, pi0, pi0, mk, seeds, cfg.delta_quantiles, device)["true_return"])
            pi0.temperature = 1.0
            greedy = lambda s: Independent(Normal(pi0(s).base_dist.loc, torch.full_like(pi0(s).base_dist.loc, 1e-4)), 1)
            res["mean"].append(evaluate_real(model, greedy, pi0, mk, seeds, cfg.delta_quantiles, device)["true_return"])
        print(f"  {name} seed {seed} done", flush=True)

    m = lambda k: (np.mean(res[k]), np.std(res[k]))
    mean_ret = m("mean")[0]
    print(f"\n== {ENVS[name]}  N={cfg.N}  BC seeds {args.seeds}  ({args.episodes} episodes each)")
    print(f"   data episode return (training budget): {data_ret:.0f}")
    print(f"   pi0 spread at temperature 1:           {m('std')[0]:.3f}")
    print(f"   {'temperature':>11} {'sampled return':>16} {'+- across seeds':>16} {'% of mean action':>17}")
    for t in temps:
        a, sd = m(t)
        print(f"   {t:>11.2f} {a:>16.0f} {sd:>16.0f} {100 * a / mean_ret if mean_ret > 0 else float('nan'):>16.0f}%")
    print(f"   {'mean action':>11} {mean_ret:>16.0f} {m('mean')[1]:>16.0f}")
    ok = [t for t in temps if mean_ret > 0 and m(t)[0] >= 0.9 * mean_ret]
    print(f"   suggested pi0_temperature: {max(ok) if ok else 'none reaches 90% of the mean action'}", flush=True)
