"""Phase 0: exact tabular pipeline on the maze family (docs/METRICS.md "Exact tabular", docs/RUNNING.md §10).

  1 collect N real transitions with the data policy      4 pi0 = reference policy (fixed)
  2 fit the world model from the data only                5 optimise in the frozen model (condition)
  3 freeze it (checksum)                                  6 save every checkpoint policy -> checkpoints.npz
  7 evaluate each checkpoint exactly under the true and the learned model -> metrics.csv, occupancy.npz, run.json

Conditions: oracle optimises in the true model (J_model must equal J_true), fixed only evaluates pi0 (baseline model
discrepancy without optimisation), learned optimises in the learned model. The true maze enters training only through
the data policy (part of the environment) and, if configured 'known', the reward and terminal flags of the entered
cell; never through T. Resume: checkpoints.npz is reused, so deleting metrics.csv and `done` re-evaluates only.
"""
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from wmx.config import TabularConfig
from wmx.envs.maze import Maze, collect, make_maze, read_map, value_iteration
from wmx.exact import (DT, Model, dirichlet_model, gap_terms, kl_d, model_of, occupancy, optimal_policy,
                       policy_gradient, tv, value, visits)
from wmx.policies.tabular import behavior_cloning
from wmx.utils import checksum, git_hash


def seeds(cfg: TabularConfig) -> dict[str, int]:
    """Independent env / data / model / opt seeds: the explicit config value, else a child of SeedSequence(cfg.seed)."""
    given = dict(env=cfg.env_seed, data=cfg.data_seed, model=cfg.model_seed, opt=cfg.opt_seed)
    kids = np.random.SeedSequence(cfg.seed).spawn(len(given))
    return {k: int(v) if v is not None else int(c.generate_state(1)[0]) for (k, v), c in zip(given.items(), kids)}


def make_env(cfg: TabularConfig, env_seed: int) -> Maze:
    spec = f"{cfg.map}:{env_seed}" if cfg.map.startswith("random:") and cfg.map.count(":") == 1 else cfg.map
    return make_maze(read_map(spec), cfg.slip, cfg.step_cost)


def behavior(m: Maze, cfg: TabularConfig) -> np.ndarray:
    """Data policy (S, A): (1 - eps) * optimal policy restricted to the route + eps * uniform."""
    allowed = None if cfg.behavior_route == "all" else np.isin(m.route, [cfg.behavior_route, ""])
    return (1 - cfg.behavior_eps) * value_iteration(m, cfg.gamma, allowed) + cfg.behavior_eps / m.T.shape[1]


def fit(cfg: TabularConfig, data: tuple[np.ndarray, ...], m: Maze) -> Model:
    """World model from the data (s, a, r, s', done). From m it reads only S, A, mu0 and, when cfg says 'known',
    r_next / step_cost / term; never m.T."""
    s, a, r, s2, done = data
    S, A = len(m.mu0), m.T.shape[1]
    T = dirichlet_model((s, a, s2), S, A, cfg.a0)
    if cfg.reward_model == "known":
        R = T @ m.r_next - m.step_cost
    else:
        n, tot = np.zeros((S, A)), np.zeros((S, A))
        np.add.at(n, (s, a), 1.0)
        np.add.at(tot, (s, a), r)
        R = np.where(n > 0, tot / np.maximum(n, 1), cfg.reward_prior)
    term = m.term.copy() if cfg.term_model == "known" else np.isin(np.arange(S), s2[done])
    return Model(torch.as_tensor(T, dtype=DT), torch.as_tensor(R, dtype=DT), torch.as_tensor(term),
                 torch.as_tensor(m.mu0, dtype=DT))


def _frozen(M: Model, pi0: torch.Tensor) -> str:
    return checksum(M.T, M.R, M.term.to(DT), M.mu0, pi0)


def run(cfg: TabularConfig, run_dir: Path) -> pd.DataFrame:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg)))
    sd, clock, g = seeds(cfg), {}, cfg.gamma
    t0 = time.perf_counter()

    # 1-4: data, frozen model, reference policy
    m = make_env(cfg, sd["env"])
    S, A = m.T.shape[:2]
    data = collect(m, behavior(m, cfg), cfg.N, cfg.data_episode_len, np.random.default_rng(sd["data"]))
    pi0 = (torch.as_tensor(behavior(m, cfg), dtype=DT) if cfg.reference == "behavior"
           else behavior_cloning(data[0], data[1], S, A, cfg.pi0_eps))
    Mt, Mh = model_of(m, m.T), fit(cfg, data, m)
    M_opt = Mt if cfg.condition == "oracle" else Mh
    clock["setup_s"] = time.perf_counter() - t0

    # 5-6: optimise in the frozen model; every checkpoint policy is saved
    ck = run_dir / "checkpoints.npz"
    if ck.exists():
        z = np.load(ck)
        if not (np.array_equal(z["T_hat"], Mh.T.numpy()) and np.array_equal(z["pi0"], pi0.numpy())):
            raise RuntimeError(f"{ck} was made from a different model or pi0; delete the run directory")
        steps, pis, opt_s = z["steps"], z["pis"], z["opt_s"]
    else:
        torch.manual_seed(sd["opt"])
        frozen, t1, out = _frozen(M_opt, pi0), time.perf_counter(), []
        policies = [(0, pi0)] if cfg.condition == "fixed" else policy_gradient(pi0, M_opt, g, cfg.lr, cfg.steps,
                                                                               cfg.every)
        for step, pi in policies:
            out.append((step, pi.numpy().copy(), time.perf_counter() - t1))
        if _frozen(M_opt, pi0) != frozen:
            raise RuntimeError("frozen world model or pi0 changed during policy optimization")
        steps, pis, opt_s = (np.array(x) for x in zip(*out))
        np.savez_compressed(ck, steps=steps, pis=pis, opt_s=opt_s, pi0=pi0.numpy(), T_hat=Mh.T.numpy(),
                            R_hat=Mh.R.numpy(), term_hat=Mh.term.numpy(), data_s=data[0], data_a=data[1],
                            data_r=data[2], data_s2=data[3], data_done=data[4])
    clock["optimise_s"] = float(opt_s[-1])

    # 7: independent exact evaluation of every checkpoint
    t2 = time.perf_counter()
    ceiling = float(value(optimal_policy(Mt, g), Mt, g))
    err = tv(M_opt, Mt)
    n_sa = np.zeros((S, A))
    np.add.at(n_sa, (data[0], data[1]), 1.0)
    unseen = torch.as_tensor(n_sa == 0)
    rows, occ = [], {"true": [], "model": []}
    for step, pi, s_ in zip(steps, pis, opt_s):
        pi = torch.as_tensor(pi)
        row = dict(step=int(step), opt_s=float(s_), J_model=float(value(pi, M_opt, g)), J_true=float(value(pi, Mt, g)))
        for k, M in (("true", Mt), ("model", M_opt)):
            o = occupancy(pi, M, g)
            w = o / o.sum()
            occ[k].append(o.numpy())
            row |= {f"d_{k}": kl_d(pi, pi0, visits(pi, M, cfg.kl_gamma, cfg.kl_H)),
                    f"tv_w_{k}": float((w * err).sum()), f"unseen_{k}": float(w[unseen].sum())}
        rows.append(row | gap_terms(pi, M_opt, Mt, g))
    df = pd.DataFrame(rows)
    df["gap"] = df.J_model - df.J_true
    df["abs_gap"] = df.gap.abs()
    df["gap_increase"] = df.gap - df.gap.iloc[0]
    df["improve_true"] = df.J_true - df.J_true.iloc[0]
    df["improve_model"] = df.J_model - df.J_model.iloc[0]
    df["inverted"] = (df.improve_model > 0) & (df.improve_true < 0)   # model says better than pi0, truth says worse
    df = df.assign(ceiling=ceiling, tv_max=float(err[~Mt.term].max()), grad_evals=df.step,
                   **{k: v for k, v in asdict(cfg).items() if not isinstance(v, (list, dict))},
                   **{f"seed_{k}": v for k, v in sd.items()})
    clock["evaluate_s"] = time.perf_counter() - t2

    # integrity checks (raise: a failed run has no `done`)
    if (df.J_true > ceiling + 1e-9).any():
        raise RuntimeError("a checkpoint beats the true optimum: evaluation bug")
    parts = df.gap_reward + df.gap_transition + df.gap_termination
    if (parts - df.gap).abs().max() > 1e-8:
        raise RuntimeError(f"gap decomposition off by {(parts - df.gap).abs().max():.2e}")
    if cfg.condition == "oracle" and df.abs_gap.max() > 1e-9:
        raise RuntimeError("oracle: true and imagined returns differ")

    df.to_csv(run_dir / "metrics.csv", index=False)
    np.savez_compressed(run_dir / "occupancy.npz", steps=steps, true=np.stack(occ["true"]),
                        model=np.stack(occ["model"]))
    (run_dir / "run.json").write_text(json.dumps(dict(git=git_hash(), seeds=sd, S=S, A=A, **clock), indent=1))
    (run_dir / "done").touch()
    return df
