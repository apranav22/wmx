"""Setting D (task `crafter`): offline data -> frozen RSSM + frozen BC pi0 -> actor-critic in imagination only, far
past the usual stopping point; one row per checkpoint in the common schema (metrics.csv) + paired per-episode returns
(evals.npz). Training episodes are a random-order prefix of the dataset's episodes (nested in N for a seed, the same
episode mixture for every N); validation uses val_N steps of other episodes."""
from pathlib import Path

import numpy as np
import pandas as pd

from wmx.config import CrafterConfig
from wmx.data.replay import SequenceSampler, load_dataset, select_budget
from wmx.envs.crafter import N_ACTIONS, CrafterEnv
from wmx.models.rssm import SIZES, WorldModel
from wmx.policies.actor_critic import DiscreteActor
from wmx.train.imagination import load_or_train, run_ac, validate
from wmx.utils import get_device, n_params, seed_everything, start_run

# Fields that determine the world model and pi0 (not H or the AC settings), used as the cache key.
WM_FIELDS = ("data_dir", "N", "size", "seed", "stoch", "classes", "latent_unimix", "wm_steps", "wm_lr", "batch",
             "seq_len", "kl_free", "kl_dyn", "kl_rep", "grad_clip", "pi0_eps", "bc_steps", "bc_lr")


def run(cfg: CrafterConfig, run_dir: Path) -> pd.DataFrame:
    start_run(cfg, run_dir)
    rng, device = np.random.default_rng(cfg.seed), get_device(cfg.device)
    ds = load_dataset(cfg.data_dir)
    episodes, held = select_budget(ds, cfg.N, rng, holdout=cfg.val_N)
    sampler = SequenceSampler(ds, episodes, cfg.seq_len, N_ACTIONS)
    wm = WorldModel(SIZES[cfg.size], (64, 64, 3), N_ACTIONS, cfg.stoch, cfg.classes, cfg.latent_unimix, cfg.kl_free,
                    cfg.kl_dyn, cfg.kl_rep).to(device)
    pi0 = DiscreteActor(wm.state_dim, wm.hidden, N_ACTIONS, cfg.pi0_eps).to(device)
    wm, pi0 = load_or_train(cfg, WM_FIELDS, wm, pi0, sampler, np.random.default_rng([cfg.seed, 1]), device)
    seed_everything(cfg.seed + 3)  # val_* must not depend on whether the world model came from the cache
    val = validate(wm, SequenceSampler(ds, held, cfg.seq_len, N_ACTIONS), cfg, np.random.default_rng([cfg.seed, 4]),
                   device)
    seed_everything(cfg.seed + 1)  # same AC streams whether or not the world model came from the cache
    P = n_params(wm)
    info = dict(env="crafter", arch="rssm", N=cfg.N, P=P, P_exact=P, size=cfg.size, ensemble_size=np.nan, H=cfg.H,
                gamma=cfg.gamma, effective_horizon=1 / (1 - cfg.gamma), T_eval=cfg.episode_length, seed=cfg.seed,
                ceiling=np.nan, held_out=cfg.held_out, **val)
    seeds = [cfg.eval_seed + i for i in range(cfg.eval_episodes)]            # the same initial worlds for every run
    return run_ac(cfg, run_dir, wm, pi0, sampler, lambda s: CrafterEnv(s, cfg.episode_length), seeds, device, info,
                  hidden=wm.hidden)
