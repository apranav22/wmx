"""Per-run pipeline (CONTEXT.md §4) for vector-observation envs (Task 3 MuJoCo, Task 5 ablations): offline data ->
frozen world model (ensemble | rssm | tdmpc2 at a matched parameter count) + frozen BC pi0 -> imagination
actor-critic (optionally MOPO-penalized) or CEM/MPPI planning, one row per checkpoint / planner setting."""
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from wmx.config import VectorConfig
from wmx.data.replay import SequenceSampler, load_dataset, select_budget
from wmx.envs.vector import make_env
from wmx.models.ensemble import Ensemble
from wmx.models.probe import ObsProbe
from wmx.models.rssm import WorldModel
from wmx.models.tdmpc2 import TDMPC2
from wmx.policies.actor_critic import DiscreteActor, GaussianActor
from wmx.policies.planning import plan
from wmx.train.imagination import checkpoint, evaluate_real, finish, load_or_train, run_ac
from wmx.utils import checksum, get_device, guard_step, n_params, n_step_params, seed_everything, start_run

# Fields that determine the world model and pi0 (not the optimizer), used as the cache key.
WM_FIELDS = ("env_id", "env_kwargs", "sticky", "sparse_reward", "friction", "data_dir", "N", "holdout", "seed", "arch",
             "params", "layers", "members", "stoch", "classes", "latent_unimix", "kl_free", "kl_dyn", "kl_rep", "latent",
             "num_q", "gamma", "wm_steps", "wm_lr", "batch", "seq_len", "grad_clip", "pi0_eps", "max_std", "bc_steps",
             "bc_lr", "params_match", "bc_action_eps")


def match_params(make: Callable[[int], nn.Module], target: int,
                 count: Callable[[nn.Module], int] = n_params) -> tuple[nn.Module, int]:
    """Smallest width w (multiple of 8, <= 4096) with count(make(w)) >= target; binary search (params grow with w).
    Returns (model, w)."""
    lo, hi = 1, 512
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if count(make(8 * mid)) >= target else (mid + 1, hi)
    model = make(8 * lo)
    if count(model) < target:
        raise ValueError(f"params={target} unreachable with width <= 4096")
    return model, 8 * lo


def build(cfg: VectorConfig, obs_dim: int, act_dim: int, mean: torch.Tensor, std: torch.Tensor) -> tuple[nn.Module, int]:
    makers = {
        "ensemble": lambda w: Ensemble(obs_dim, act_dim, w, cfg.layers, cfg.members, mean, std),
        "rssm": lambda w: WorldModel((w, w, 0), (obs_dim,), act_dim, cfg.stoch, cfg.classes, cfg.latent_unimix,
                                     cfg.kl_free, cfg.kl_dyn, cfg.kl_rep),
        "tdmpc2": lambda w: TDMPC2(obs_dim, act_dim, w, cfg.latent, cfg.gamma, cfg.num_q),
    }
    # params_match step: equal capacity where it matters for exploitation, the model that generates imagined rollouts.
    # Matching total params instead gave TD-MPC2 ~10% dynamics (its 5 Q heads) and the RSSM ~35% (encoder/decoder).
    return match_params(makers[cfg.arch], cfg.params, n_step_params if cfg.params_match == "step" else n_params)


@torch.no_grad()
def holdout_error(model, sampler: SequenceSampler, std: torch.Tensor, rng: np.random.Generator, device: torch.device,
                  batches: int = 20, B: int = 64) -> float:
    """Native held-out one-step error (logged as holdout_error_native): mean over held-out windows of
    ((o_hat_t - o_t) / std)^2, o_hat_t = model.one_step_pred. NOT comparable across archs: each decodes differently
    (ensemble: none, RSSM: its decoder, TD-MPC2: its 1-layer probe). holdout_error is the shared probe's (models.probe)."""
    errs = []
    for _ in range(batches):
        b = sampler.sample(B, rng, device)
        errs.append((((model.one_step_pred(b) - b["obs"][:, 1:]) / std) ** 2).mean().item())
    return float(np.mean(errs))


def run_bon(cfg: VectorConfig, run_dir: Path, model, pi0: GaussianActor, rng: np.random.Generator,
            device: torch.device, info: dict, probe: ObsProbe | None = None) -> pd.DataFrame:
    """Best-of-n planning, the sampling arm of Gao et al. (2023), as the open-loop best-of-n of the FrozenLake exp0
    branch. From each of bon_starts real start states: sample bon_pool action sequences of bon_horizon steps by running
    pi0 inside the frozen model, score each by its imagined return, and replay every sequence open-loop in the real env
    from the same start state (VectorEnv reset with the same seed; MuJoCo is deterministic given the seed).
    For n = 1, 2, 4, ..., bon_pool the pool is split into bon_pool / n disjoint blocks and each block's imagined-best
    sequence is selected. That selection is best-of-n of pi0-in-the-model sequences, so KL = log n - (n - 1) / n
    exactly: d = sqrt(log n - (n - 1) / n), the same for d_imag and d_real, with no estimate. n = 1 is a plain pi0
    sample (d = 0). Row k = log2 n. Returns are undiscounted sums over the bon_horizon steps (imagined: weighted by the
    model's continue probability, as in evaluate_imag), so this arm's levels are not comparable to full-episode
    returns. Its reference level is pi0's open-loop return (row 0); pi0's closed-loop return over full episodes is
    logged as pi0_closed_loop_return. delta_q* are pi0's (closed-loop, real states), as at row 0 of every other arm.
    Large n are noisy: at n = bon_pool there is one selected sequence per start state. The d formula assumes no ties
    in imagined return (continuous scores); an untrained reward head that scores every sequence alike gives d = 0."""
    frozen = checksum(*model.parameters(), *pi0.parameters())
    P, L = cfg.bon_pool, cfg.bon_horizon
    env = make_env(cfg, 0)
    r_img, r_true = [], []
    for start in [int(x) for x in rng.integers(2**31, size=cfg.bon_starts)]:
        env.seed = start
        o = torch.as_tensor(env.reset(), device=device)
        obs0 = o[None].expand(P, *o.shape)
        with torch.no_grad():
            s = model.observe_step(model.init_state(P, device), torch.zeros(P, model.act_dim, device=device), obs0,
                                   torch.ones(P, device=device))[0]
            w, ret, acts = torch.ones(P, device=device), torch.zeros(P, device=device), []
            for _ in range(L):
                a = pi0(s).sample()
                acts.append(pi0.to_env(a))
                s, r, c = model.step(s, pi0.to_vec(a))
                s, r, c, _ = guard_step(model, s, r, c)
                ret += w * r
                w = w * c
        acts = torch.stack(acts, 1).cpu().numpy()                             # (P, L, A) env actions
        true = np.zeros(P)
        for i in range(P):                                                    # open-loop replay, same start state
            env.seed = start
            env.reset()
            for t in range(L):
                _, rew, _, done = env.step(acts[i, t])
                true[i] += rew
                if done:
                    break
        r_img.append(ret.cpu().numpy())
        r_true.append(true)
    Ri, Rt = np.stack(r_img), np.stack(r_true)                                # (starts, P)
    seeds = [int(x) for x in rng.integers(2**31, size=cfg.eval_episodes)]
    ref = evaluate_real(model, pi0, pi0, lambda s: make_env(cfg, s), seeds, cfg.delta_quantiles, device, probe)
    rows = []
    for k in range(int(np.log2(P)) + 1):
        n = 2 ** k
        blocks_i, blocks_t = Ri.reshape(len(Ri), P // n, n), Rt.reshape(len(Rt), P // n, n)
        best = blocks_i.argmax(-1)[..., None]
        sel_i = np.take_along_axis(blocks_i, best, -1).ravel()
        sel_t = np.take_along_axis(blocks_t, best, -1).ravel()
        d = float(np.sqrt(max(np.log(n) - (n - 1) / n, 0.0)))
        rows.append(dict(seed=cfg.seed, step=k, **info, n=n, selected=len(sel_t), imagined_return=sel_i.mean(),
                         true_return=sel_t.mean(), true_return_se=sel_t.std() / np.sqrt(len(sel_t)), d_imag=d,
                         d_real=d, real_env_steps=env.steps + ref["real_env_steps"],
                         pi0_closed_loop_return=ref["true_return"],
                         **{key: v for key, v in ref.items() if key.startswith("delta")}))
        print(f"n {n}", {key: rows[-1][key] for key in ("imagined_return", "true_return", "d_real")}, flush=True)
    pd.DataFrame(rows).to_csv(run_dir / "metrics.csv", index=False)
    return finish(run_dir, rows, model, pi0, frozen)


def plan_settings(cfg: VectorConfig) -> list[tuple[int, int, float]]:
    """(step, iterations, alpha) per row, in increasing optimization pressure; row 0 is pi0 (d = 0).
    plan_axis iters: step = iterations, alpha 1. plan_axis alpha: max(plan_iters) iterations, step = row index."""
    if cfg.plan_axis == "iters":
        return [(i, i, 1.0) for i in cfg.plan_iters]
    return [(k, max(cfg.plan_iters), a) for k, a in enumerate(cfg.plan_alphas)]


def run_plan(cfg: VectorConfig, run_dir: Path, model, pi0: GaussianActor, obs0: torch.Tensor, rng: np.random.Generator,
             device: torch.device, info: dict, probe: ObsProbe | None = None) -> pd.DataFrame:
    """One row per planner setting (plan_settings). TD-MPC2 adds its Q as the terminal value (MPPI as in the paper);
    other models plan on the H-step model return. Resumable at row granularity: rows already in metrics.csv are kept
    and their settings skipped (the eval RNG then differs from an uninterrupted run)."""
    frozen = checksum(*model.parameters(), *pi0.parameters())
    terminal = (lambda z: model.q(z, torch.tanh(pi0(z).mean))) if cfg.arch == "tdmpc2" else None
    path = run_dir / "metrics.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    for step, iters, alpha in plan_settings(cfg)[len(rows):]:
        policy = lambda s: plan(model, pi0, s, cfg.H, cfg.gamma, iters, cfg.plan_pop, cfg.plan_elites,
                                cfg.plan_temperature, terminal, alpha)
        rows.append(checkpoint(cfg, step, model, policy, pi0, obs0, lambda s: make_env(cfg, s), rng, device,
                               info | dict(plan_iters_used=iters, plan_alpha=alpha), probe))
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"iters {iters} alpha {alpha}", {k: rows[-1][k] for k in ("imagined_return", "true_return", "d_real")},
              flush=True)
    return finish(run_dir, rows, model, pi0, frozen)


def run(cfg: VectorConfig, run_dir: Path) -> pd.DataFrame:
    start_run(cfg, run_dir)
    rng, device = np.random.default_rng(cfg.seed), get_device(cfg.device)

    # 1. offline data (training budget N + held-out episodes)
    ds = load_dataset(cfg.data_dir)
    env = make_env(cfg, cfg.seed)
    discrete, A = env.discrete, env.act_dim
    if discrete != np.issubdtype(ds["action"].dtype, np.integer):
        raise ValueError(f"dataset {cfg.data_dir} action type does not match env {cfg.env_id}")
    if cfg.optimizer == "plan" and discrete:
        raise ValueError("CEM/MPPI planning is implemented for continuous actions only")
    train_eps, hold_eps = select_budget(ds, cfg.N, rng, cfg.holdout)
    sampler = SequenceSampler(ds, train_eps, cfg.seq_len, A if discrete else None)
    obs = np.concatenate([ds["obs"][s:e] for s, e in train_eps])
    mean, std = torch.as_tensor(obs.mean(0)), torch.as_tensor(obs.std(0) + 1e-6)

    # 2-3. frozen world model + frozen pi0
    model, width = build(cfg, env.obs_dim, A, mean, std)
    model = model.to(device)
    pi0 = (DiscreteActor(model.state_dim, cfg.ac_hidden, A, cfg.pi0_eps) if discrete else
           GaussianActor(model.state_dim, cfg.ac_hidden, A, cfg.pi0_eps, cfg.max_std)).to(device)
    model, pi0 = load_or_train(cfg, WM_FIELDS, model, pi0, sampler, np.random.default_rng([cfg.seed, 1]), device)
    if cfg.pi0_temperature != 1:   # after BC and the cache, so cached models stay valid (not in WM_FIELDS)
        if discrete:
            raise ValueError("pi0_temperature applies to continuous (Gaussian) actors only")
        pi0.temperature = cfg.pi0_temperature
    hold_sampler = SequenceSampler(ds, hold_eps, cfg.seq_len, A if discrete else None)
    hold_native = holdout_error(model, hold_sampler, std.to(device), np.random.default_rng([cfg.seed, 2]), device)

    # shared obs probe (models/probe.py): one-step error and delta in the same units for every arch; cached per run
    seed_everything(cfg.seed + 2)
    probe = ObsProbe(model.state_dim, env.obs_dim, mean, std).to(device)
    if (run_dir / "probe.pt").exists():
        probe.load_state_dict(torch.load(run_dir / "probe.pt", map_location=device))
        probe.requires_grad_(False).eval()
    else:
        probe.fit(model, sampler, cfg.probe_steps, cfg.batch, np.random.default_rng([cfg.seed, 3]), device)
        torch.save(probe.state_dict(), run_dir / "probe.pt")
    hold = probe.error(model, hold_sampler, np.random.default_rng([cfg.seed, 2]), device)
    seed_everything(cfg.seed + 1)

    # 4-6. optimize pi in the frozen model
    obs0 = torch.as_tensor(np.asarray(ds["obs"][[s for s, _ in train_eps[: cfg.imag_starts]]]), device=device)
    # M = the matched count (scaling-law factor); both counts are logged so either can be used in analysis
    m_total, m_step = n_params(model), n_step_params(model)
    acts = np.concatenate([ds["action"][s:e - 1] for s, e in train_eps])  # e - 1: last row is a placeholder action
    saturated = float((np.abs(acts) > 1 - cfg.bc_action_eps).mean()) if not discrete else 0.0
    info = dict(N=cfg.N, M=m_step if cfg.params_match == "step" else m_total, M_total=m_total, M_step=m_step,
                params_match=cfg.params_match, H=cfg.H, arch=cfg.arch, width=width, env_id=cfg.env_id,
                optimizer=cfg.optimizer, mopo_lambda=cfg.mopo_lambda, pi0_temperature=cfg.pi0_temperature,
                holdout_error=hold,
                holdout_error_native=hold_native, bc_saturated_frac=saturated, held_out=cfg.held_out)
    print(f"{cfg.arch}: width {width}, M_step {m_step}, M_total {m_total}, holdout_error {hold:.4f} "
          f"(native {hold_native:.4f}), saturated actions {saturated:.4f}", flush=True)
    if cfg.optimizer == "plan":
        return run_plan(cfg, run_dir, model, pi0, obs0, rng, device, info, probe)
    if cfg.optimizer == "bon":
        return run_bon(cfg, run_dir, model, pi0, rng, device, info, probe)
    return run_ac(cfg, run_dir, model, pi0, sampler, obs0, lambda s: make_env(cfg, s), rng, device, info,
                  hidden=cfg.ac_hidden, mopo=cfg.mopo_lambda, probe=probe)
