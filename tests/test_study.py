"""Study E1-E6: new metrics, data design, interventions, optimizers and analysis (no experiment results needed)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from wmx.analysis.study import cluster_ci, fit_N, summarize_run, validate_N
from wmx.config import make_config
from wmx.envs.maze import make_maze, random_maze, structure
from wmx.exact import (DT, B_bound, Model, eps_obs, gap_contributions, kl_d, model_of, optimal_policy,
                       pair_inversions, policy_gradient, policy_values, sample_policies, value, visits)
from wmx.train.tabular import dataset, fit, inject, make_env, optimise, reference, run

TWO = "configs/maps/two_route.txt"
G = 0.9


def cfg(**kw):
    d = yaml.safe_load(Path("configs/study/base.yaml").read_text())
    return make_config(d | dict(exp="test", N=300, steps=30, every=10) | kw)


def rand_model(rng, S=6, A=3, term_p=0.3) -> Model:
    return Model(torch.as_tensor(rng.dirichlet(np.ones(S), (S, A))), torch.as_tensor(rng.uniform(0, 1, (S, A))),
                 torch.as_tensor(rng.random(S) < term_p), torch.as_tensor(rng.dirichlet(np.ones(S))))


def test_eps_obs_and_pair_inversions_by_hand():
    jt, jm = [0.0, 1.0, 0.5], [0.0, 1.0, 2.0]
    assert eps_obs(jt, jm) == pytest.approx(0.5)            # pair (1, 2): model +1, truth -0.5 -> min = 0.5
    assert pair_inversions(jt, jm) == pytest.approx(1 / 3)
    assert eps_obs([0, 1, 2], [0, 1, 2]) == 0.0 and eps_obs([1.0], [1.0]) == 0.0


def test_gap_contributions_sum_to_gap():
    rng = np.random.default_rng(0)
    for _ in range(30):
        M, Mh = rand_model(rng), rand_model(rng)
        Mh = Mh._replace(mu0=M.mu0)
        pi = torch.as_tensor(rng.dirichlet(np.ones(3), 6))
        c, e = gap_contributions(pi, Mh, M, G)
        assert float(c.sum()) == pytest.approx(float(value(pi, Mh, G) - value(pi, M, G)), abs=1e-10)
        assert c.shape == e.shape == (6, 3)


def test_datasets_are_nested_prefixes():
    c = cfg(p_B=0.2)
    m = make_env(c, 0)
    small, big = (dataset(cfg(p_B=0.2, N=n), m, 7) for n in (300, 2000))
    assert all(np.array_equal(x, y[:300]) for x, y in zip(small, big))


def test_route_b_mixture_raises_route_b_coverage():
    m = make_env(cfg(), 0)
    share = [np.mean(m.route[dataset(cfg(N=3000, p_B=p), m, 1)[0]] == "b") for p in (0.0, 0.5)]
    assert share[1] > share[0] + 0.05


def test_reference_policy_does_not_depend_on_data_or_N():
    m = make_env(cfg(), 0)
    assert torch.equal(reference(m, cfg(N=500, p_B=0.0)), reference(m, cfg(N=5000, p_B=0.5)))


def test_state_reward_is_shared_and_bound_holds():
    c = cfg(reward_on="state", term_model="known", N=500)
    m = make_env(c, 0)
    assert not m.term.any() and m.absorbing.any()
    Mt, Mh = model_of(m, m.T), fit(c, dataset(c, m, 0), m)
    assert torch.allclose(Mh.R, Mt.R)                          # R(s, a) = r(s): shared exactly
    delta = float((0.5 * (Mh.T - Mt.T).abs().sum(-1)).max())
    for _, pi in policy_gradient(reference(m, c), Mh, c.gamma, 1.0, 40, 10):
        assert abs(float(value(pi, Mh, c.gamma) - value(pi, Mt, c.gamma))) <= B_bound(1 / (1 - c.gamma), delta) + 1e-9


def test_injection_keeps_distributions_and_is_local():
    c = cfg(condition="injected", inject_cells="4,5", inject_mag=0.3, inject_sign=1)
    m = make_env(c, 0)
    Mt = model_of(m, m.T)
    Mi = inject(c, m, Mt)
    assert torch.allclose(Mi.T.sum(-1), torch.ones(Mi.T.shape[:2], dtype=DT))
    s = m.cells.index((4, 5))
    changed = (Mi.T - Mt.T).abs().sum((1, 2)) > 0
    assert changed[s] and changed.sum() == 1
    assert torch.equal(inject(cfg(condition="injected", inject_cells="b", inject_mag=0.0), m, Mt).T, Mt.T)
    # optimistic injection cannot lower the optimal value, pessimistic cannot raise it (Bellman monotonicity)
    best = lambda M: float(value(optimal_policy(M, c.gamma), M, c.gamma))
    up, down = (best(inject(cfg(condition="injected", inject_cells="b", inject_mag=0.3, inject_sign=sg), m, Mt))
                for sg in (1, -1))
    assert up >= best(Mt) - 1e-9 >= down - 2e-9


def test_best_of_k_policies():
    rng = np.random.default_rng(1)
    M = rand_model(rng, term_p=0.0)
    pi0 = rng.dirichlet(np.ones(3), 6)
    acts = sample_policies(pi0, 4000, rng)
    assert acts.shape == (4000, 6)
    assert np.allclose([np.mean(acts[:, 0] == a) for a in range(3)], pi0[0], atol=0.03)
    v = policy_values(acts[:5], M, G)
    eye = torch.eye(3, dtype=DT)
    assert np.allclose(v, [float(value(eye[torch.as_tensor(a)], M, G)) for a in acts[:5]])
    c = cfg(optimizer="bok", K_log2_max=6)
    m = make_env(c, 0)
    Mt = model_of(m, m.T)
    out = optimise(c, Mt, reference(m, c), 3)
    scores = [float(value(p, Mt, c.gamma)) for _, p, _ in out]
    assert [k for k, _, _ in out] == [2**i for i in range(7)] and scores == sorted(scores)


def test_kl_penalty_limits_divergence():
    c = cfg()
    m = make_env(c, 0)
    Mh, pi0 = fit(c, dataset(c, m, 0), m), reference(m, c)
    d = [kl_d(p, pi0, visits(p, Mh, c.kl_gamma)) for _, p in (list(policy_gradient(pi0, Mh, c.gamma, 2.0, 60, 60, k,
                                                                                   c.kl_gamma))[-1] for k in (0.0, 1.0))]
    assert d[1] < d[0]


def test_random_maze_family_is_valid_and_measured():
    for seed in range(5):
        g = random_maze(8, 8, seed, 0.25, 0.15, "random", 4)
        m = make_maze(g, 0.2, 0.0)
        st = structure(m)
        assert st["shortest_path"] >= 4 and st["n_floor"] > 0 and 0 <= st["hazard_density"] <= 1
    fl = structure(make_maze([l for l in Path("configs/maps/frozenlake8x8.txt").read_text().splitlines() if l],
                             2 / 3, 0.0))                     # no wall border
    assert fl["shortest_path"] == 14 and fl["hazard_density"] == pytest.approx(10 / 64)


def test_summarize_run_censoring_and_reference_gap():
    base = dict(ceiling=1.0, tv_w_true=0.0, unseen_true=0.0, opt_s=0.0)
    P = dict(decline_frac=0.1, inversion_frac=0.05, d_ref=0.5)
    rising = pd.DataFrame(dict(J_true=[0.1, 0.2, 0.3], J_model=[0.1, 0.2, 0.3], d_true=[0, 0.2, 0.4], step=[0, 1, 2]))
    r = summarize_run(rising.assign(**base), P)
    assert r["peak_status"] == "censored" and np.isnan(r["d_peak"]) and r["d_peak_lower"] == 0.4
    assert np.isnan(r["gap_dref"]) and not r["dref_reached"]          # d_ref = 0.5 never reached: no extrapolation
    peaked = pd.DataFrame(dict(J_true=[0.1, 0.5, 0.2], J_model=[0.1, 0.5, 0.9], d_true=[0, 0.4, 0.8], step=[0, 1, 2]))
    r = summarize_run(peaked.assign(**base), P)
    assert r["peak_status"] == "identified" and r["d_peak"] == 0.4 and r["eps_obs"] == pytest.approx(0.3)
    assert r["gap_dref"] == pytest.approx(0.0 + 0.25 * 0.7) and r["drawdown"] == pytest.approx(0.3)
    assert r["meaningful"] and r["first_decline_step"] == 2


def test_cluster_ci_and_heldout_never_enter_the_fit():
    rng = np.random.default_rng(2)
    Ns = [500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
    runs = pd.DataFrame([dict(N=n, seed=s, y=2 * (n / 1e3) ** -0.5 + rng.normal(0, 0.01)) for n in Ns for s in range(8)])
    t = cluster_ci(runs, ["N"], ["y"], "seed", rng, 200)
    assert (t.y_lo <= t.y).all() and (t.y <= t.y_hi).all()
    split = dict(fit_max=10000, select=20000, test=[50000, 100000])
    a = validate_N(runs, "y", split, "seed", np.random.default_rng(0), 20)
    b = validate_N(runs.assign(y=np.where(runs.N >= 50000, 99.0, runs.y)), "y", split, "seed", np.random.default_rng(0), 20)
    assert np.allclose(a.pred, b.pred, equal_nan=True)                # held-out values cannot change predictions
    best = a[a.form == "power"]
    assert (best.abs_err < 0.05).all()
    assert fit_N("power", np.array([500.0, 1000.0]), np.array([1.0, 0.7])) is None   # too few points


def test_study_pipeline_conditions_and_local_arrays(tmp_path):
    for kw in (dict(condition="learned", save_local=True), dict(condition="injected", inject_cells="b", inject_mag=0.2),
               dict(optimizer="bok", K_log2_max=5), dict(optimizer="pg_kl", kl_coef=0.1),
               dict(map="random", maze_gen=dict(rows=6, cols=6, p_wall=0.2, p_hazard=0.1, placement="corners",
                                                min_path=1), env_seed=3, behavior_route="all", ref_route="all"),
               dict(reward_on="state", term_model="known")):
        name = "_".join(f"{k}" for k in kw)
        df = run(cfg(**kw), tmp_path / name)
        assert (tmp_path / name / "done").exists() and (df.gap_local - df.gap).abs().max() < 1e-8
    z = np.load(tmp_path / "condition_save_local" / "local.npz")
    assert z["contrib"].shape[1:] == z["n_sa"].shape and np.allclose(z["contrib"].sum((1, 2)),
                                                                     pd.read_csv(tmp_path / "condition_save_local" /
                                                                                 "metrics.csv").gap)
