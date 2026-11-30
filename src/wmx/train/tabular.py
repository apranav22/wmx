"""Exact tabular pipeline on the maze family (docs/METRICS.md "Exact tabular", docs/RUNNING.md §9-10).

  1 collect N real transitions with the data policy      4 pi0 = fixed reference policy (same for every N, p_B, seed)
  2 fit the world model from the data only                5 optimise in the frozen model (condition, optimizer)
  3 freeze it (checksum)                                  6 save every checkpoint policy -> checkpoints.npz
  7 evaluate each checkpoint exactly under the true and the optimisation model -> metrics.csv [, local.npz], run.json

Conditions: oracle optimises in the true model (J_model must equal J_true); fixed only evaluates pi0 (baseline model
discrepancy without optimisation); learned optimises in the learned model; injected optimises in the true model with
a localized artificial perturbation (an intervention, not an estimate). The true maze enters training only through the
data and reference route policies (part of the experimental design) and, when configured 'known', the reward functions
and terminal / absorbing cells; never through T. Datasets are nested: the same data seed gives the same transition
stream, so the N-dataset is the first N transitions of any larger one. Resume: checkpoints.npz is reused, so deleting
metrics.csv and `done` re-evaluates only.
"""
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from wmx.config import TabularConfig
from wmx.envs.maze import Maze, collect, greedy_route, make_maze, random_maze, read_map, structure, value_iteration
from wmx.exact import (DT, Model, dirichlet_model, gap_contributions, gap_terms, kl_d, model_of, occupancy,
                       optimal_policy, policy_gradient, policy_values, sample_policies, tv, value, values, visits)
from wmx.utils import checksum, git_hash


def seeds(cfg: TabularConfig) -> dict[str, int]:
    """Independent env / data / model / opt seeds: the explicit config value, else a child of SeedSequence(cfg.seed)."""
    given = dict(env=cfg.env_seed, data=cfg.data_seed, model=cfg.model_seed, opt=cfg.opt_seed)
    kids = np.random.SeedSequence(cfg.seed).spawn(len(given))
    return {k: int(v) if v is not None else int(c.generate_state(1)[0]) for (k, v), c in zip(given.items(), kids)}


def make_env(cfg: TabularConfig, env_seed: int) -> Maze:
    if cfg.map == "random":
        g = cfg.maze_gen
        grid = random_maze(g["rows"], g["cols"], env_seed, g["p_wall"], g["p_hazard"], g["placement"], g["min_path"])
    elif cfg.map.startswith("random:") and cfg.map.count(":") == 1:
        grid = read_map(f"{cfg.map}:{env_seed}")
    else:
        grid = read_map(cfg.map)
    return make_maze(grid, cfg.slip, cfg.step_cost, cfg.reward_on)


def route_policy(m: Maze, route: str, eps: float, gamma: float) -> np.ndarray:
    """(1 - eps) * optimal policy restricted to route cells (a | b | all) + eps * uniform, (S, A)."""
    allowed = None if route == "all" else np.isin(m.route, [route, ""])
    return (1 - eps) * value_iteration(m, gamma, allowed) + eps / m.T.shape[1]


def behavior(m: Maze, cfg: TabularConfig) -> np.ndarray:
    """Main data policy (S, A); with p_B > 0 an episode follows the route-B policy instead (see `dataset`)."""
    return route_policy(m, cfg.behavior_route, cfg.behavior_eps, cfg.plan_gamma)


def reference(m: Maze, cfg: TabularConfig) -> torch.Tensor:
    return torch.as_tensor(route_policy(m, cfg.ref_route, cfg.ref_eps, cfg.plan_gamma), dtype=DT)


def dataset(cfg: TabularConfig, m: Maze, data_seed: int) -> tuple[np.ndarray, ...]:
    alt = route_policy(m, "b", cfg.behavior_eps, cfg.plan_gamma) if cfg.p_B > 0 else None
    if alt is not None and not (m.route == "b").any():
        raise ValueError("p_B > 0 needs a map with route-b cells")
    return collect(m, behavior(m, cfg), cfg.N, cfg.data_episode_len, np.random.default_rng(data_seed), alt, cfg.p_B)


def fit(cfg: TabularConfig, data: tuple[np.ndarray, ...], m: Maze) -> Model:
    """World model from the data (s, a, r, s', done). From m it reads only S, A, mu0 and, when cfg says 'known', the
    reward functions (reward_model) and the terminal / absorbing cells with their self-loops (term_model); never the
    rest of m.T."""
    s, a, r, s2, done = data
    S, A = len(m.mu0), m.T.shape[1]
    T = dirichlet_model((s, a, s2), S, A, cfg.a0)
    if cfg.term_model == "known":
        T[m.absorbing] = m.T[m.absorbing]
        term = m.term.copy()
    else:
        term = np.isin(np.arange(S), s2[done])
    if cfg.reward_model == "known":
        R = T @ m.r_next + m.r_state[:, None] - m.step_cost
    else:
        n, tot = np.zeros((S, A)), np.zeros((S, A))
        np.add.at(n, (s, a), 1.0)
        np.add.at(tot, (s, a), r)
        R = np.where(n > 0, tot / np.maximum(n, 1), cfg.reward_prior)
    return Model(torch.as_tensor(T, dtype=DT), torch.as_tensor(R, dtype=DT), torch.as_tensor(term),
                 torch.as_tensor(m.mu0, dtype=DT))


def inject(cfg: TabularConfig, m: Maze, Mt: Model) -> Model:
    """True model with T'(.|s, a) = (1 - mag) T(.|s, a) + mag * delta(target) for every action in the chosen cells;
    target = the cell reachable from (s, a) with the highest (sign +1) or lowest (sign -1) r_next + gamma V*_true."""
    spec = str(cfg.inject_cells)
    cells = (np.flatnonzero(m.route == spec) if "," not in spec
             else [m.cells.index(tuple(int(x) for x in c.split(","))) for c in spec.split(";")])
    w = m.r_next + cfg.gamma * values(optimal_policy(Mt, cfg.gamma), Mt, cfg.gamma).numpy()
    T = m.T.copy()
    for s in cells:
        if m.absorbing[s]:
            continue
        for a in range(T.shape[1]):
            sup = np.flatnonzero(m.T[s, a] > 0)
            tgt = sup[np.argmax(cfg.inject_sign * w[sup])]
            T[s, a] = (1 - cfg.inject_mag) * m.T[s, a] + cfg.inject_mag * np.eye(len(w))[tgt]
    return model_of(m, T)


def optimise(cfg: TabularConfig, M: Model, pi0: torch.Tensor, opt_seed: int):
    """Checkpoint policies [(step, pi (S, A), extras)]. bok: step = K; extras = analytic best-of-K KL (valid only
    without ties) and the number of candidates tied with the selected score among the first K."""
    if cfg.condition == "fixed":
        return [(0, pi0, {})]
    if cfg.optimizer in ("pg", "pg_kl"):
        coef = cfg.kl_coef if cfg.optimizer == "pg_kl" else 0.0
        return [(k, p, {}) for k, p in policy_gradient(pi0, M, cfg.gamma, cfg.lr, cfg.steps, cfg.every, coef,
                                                       cfg.kl_gamma, cfg.kl_H)]
    acts = sample_policies(pi0.numpy(), 2**cfg.K_log2_max, np.random.default_rng(opt_seed))
    score, eye, out = policy_values(acts, M, cfg.gamma), torch.eye(M.R.shape[1], dtype=DT), []
    for K in (2**i for i in range(cfg.K_log2_max + 1)):
        i = int(np.argmax(score[:K]))   # first maximiser
        out.append((K, eye[torch.as_tensor(acts[i])], dict(
            bok_kl_analytic=math.log(K) - (K - 1) / K, bok_ties=int(np.isclose(score[:K], score[i], rtol=0,
                                                                                    atol=1e-12).sum()))))
    return out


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
    data = dataset(cfg, m, sd["data"])
    pi0 = reference(m, cfg)
    Mt, Mh = model_of(m, m.T), fit(cfg, data, m)
    M_opt = Mt if cfg.condition == "oracle" else inject(cfg, m, Mt) if cfg.condition == "injected" else Mh
    clock["setup_s"] = time.perf_counter() - t0

    # 5-6: optimise in the frozen model; every checkpoint policy is saved
    ck = run_dir / "checkpoints.npz"
    if ck.exists():
        z = np.load(ck, allow_pickle=True)
        if not (np.array_equal(z["T_opt"], M_opt.T.numpy()) and np.array_equal(z["pi0"], pi0.numpy())):
            raise RuntimeError(f"{ck} was made from a different model or pi0; delete the run directory")
        steps, pis, opt_s, extras = z["steps"], z["pis"], z["opt_s"], list(z["extras"])
    else:
        frozen, t1, out = _frozen(M_opt, pi0), time.perf_counter(), []
        for step, pi, ex in optimise(cfg, M_opt, pi0, sd["opt"]):
            out.append((step, pi.numpy().copy(), time.perf_counter() - t1, ex))
        if _frozen(M_opt, pi0) != frozen:
            raise RuntimeError("frozen world model or pi0 changed during policy optimization")
        steps, pis, opt_s, extras = (np.array(x) for x in zip(*out))
        np.savez_compressed(ck, steps=steps, pis=pis, opt_s=opt_s, extras=extras, pi0=pi0.numpy(),
                            T_opt=M_opt.T.numpy(), R_opt=M_opt.R.numpy(), term_opt=M_opt.term.numpy(),
                            data_s=data[0], data_a=data[1], data_r=data[2], data_s2=data[3], data_done=data[4])
        extras = list(extras)
    clock["optimise_s"] = float(opt_s[-1])

    # 7: independent exact evaluation of every checkpoint
    t2 = time.perf_counter()
    ceiling = float(value(optimal_policy(Mt, g), Mt, g))
    err = tv(M_opt, Mt)
    n_sa = np.zeros((S, A))
    np.add.at(n_sa, (data[0], data[1]), 1.0)
    seen, live = torch.as_tensor(n_sa > 0), ~Mt.term[:, None].expand(S, A)
    labelled = bool((m.route == "b").any())
    const = dict(ceiling=ceiling, tv_max=float(err[live].max()),
                 tv_max_seen=float(err[seen & live].max()) if (seen & live).any() else np.nan,
                 tv_w_data=float((torch.as_tensor(n_sa) * err).sum() / n_sa.sum()),
                 n_seen_sa=int(seen.sum()), coverage=float((seen & live).sum() / live.sum()),
                 n_data_b=int((m.route[data[0]] == "b").sum()), **structure(m))
    if labelled:
        for r in "ab":
            pr = torch.as_tensor(value_iteration(m, cfg.plan_gamma, np.isin(m.route, [r, ""])), dtype=DT)
            const |= {f"J_true_pi{r.upper()}": float(value(pr, Mt, g)), f"J_model_pi{r.upper()}": float(value(pr, M_opt, g))}
    is_a, is_b = torch.as_tensor(m.route == "a"), torch.as_tensor(m.route == "b")
    rows, local = [], {k: [] for k in ("occ_true", "occ_model", "contrib", "bellman")}
    for step, pi, s_, ex in zip(steps, pis, opt_s, extras):
        pi = torch.as_tensor(pi)
        row = dict(step=int(step), opt_s=float(s_), J_model=float(value(pi, M_opt, g)), J_true=float(value(pi, Mt, g)),
                   **ex)
        occ = {}
        for k, M in (("true", Mt), ("model", M_opt)):
            o = occupancy(pi, M, g)
            occ[k], w = o, o / o.sum()
            row |= {f"d_{k}": kl_d(pi, pi0, visits(pi, M, cfg.kl_gamma, cfg.kl_H)),
                    f"tv_w_{k}": float((w * err).sum()), f"unseen_{k}": float(w[~seen].sum())}
        c, e = gap_contributions(pi, M_opt, Mt, g)
        row |= dict(gap_pos=float(c.clamp(min=0).sum()), gap_neg=float(c.clamp(max=0).sum()), gap_local=float(c.sum()))
        if labelled:
            n = occ["true"].sum(-1)
            row |= dict(route=greedy_route(m, pi.numpy()), mass_a=float(n[is_a].sum() / n.sum()),
                        mass_b=float(n[is_b].sum() / n.sum()))
        rows.append(row | gap_terms(pi, M_opt, Mt, g))
        if cfg.save_local:
            for k, v in (("occ_true", occ["true"]), ("occ_model", occ["model"]), ("contrib", c), ("bellman", e)):
                local[k].append(v.numpy())
    df = pd.DataFrame(rows)
    df["gap"] = df.J_model - df.J_true
    df["abs_gap"] = df.gap.abs()
    df["gap_increase"] = df.gap - df.gap.iloc[0]
    df["improve_true"] = df.J_true - df.J_true.iloc[0]
    df["improve_model"] = df.J_model - df.J_model.iloc[0]
    df["inverted"] = (df.improve_model > 0) & (df.improve_true < 0)   # model says better than pi0, truth says worse
    df = df.assign(grad_evals=df.step if cfg.optimizer != "bok" else 0, **const,
                   **{k: v for k, v in asdict(cfg).items() if not isinstance(v, (list, dict))},
                   **{f"seed_{k}": v for k, v in sd.items()})
    clock["evaluate_s"] = time.perf_counter() - t2

    # integrity checks (raise: a failed run has no `done`)
    if (df.J_true > ceiling + 1e-9).any():
        raise RuntimeError("a checkpoint beats the true optimum: evaluation bug")
    for parts in (df.gap_reward + df.gap_transition + df.gap_termination, df.gap_local):
        if (parts - df.gap).abs().max() > 1e-8:
            raise RuntimeError(f"gap decomposition off by {(parts - df.gap).abs().max():.2e}")
    if cfg.condition == "oracle" and df.abs_gap.max() > 1e-9:
        raise RuntimeError("oracle: true and imagined returns differ")

    df.to_csv(run_dir / "metrics.csv", index=False)
    if cfg.save_local:
        np.savez_compressed(run_dir / "local.npz", steps=steps, n_sa=n_sa, tv=err.numpy(),
                            cells=np.array(m.cells), grid=np.array(m.grid), **{k: np.stack(v) for k, v in local.items()})
    (run_dir / "run.json").write_text(json.dumps(dict(git=git_hash(), seeds=sd, S=S, A=A, **clock), indent=1))
    (run_dir / "done").touch()
    return df
