"""Phase 0: mathematical checks of src/wmx/exact.py and the tabular pipeline (src/wmx/train/tabular.py)."""
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from wmx.config import make_config
from wmx.envs.maze import collect
from wmx.exact import (DT, Model, gap_terms, kl_d, occupancy, optimal_policy, policy_gradient, value, values,
                       visits)
from wmx.train.tabular import behavior, fit, make_env, run, seeds
from wmx.utils import checksum

G = 0.9


def rand_model(rng, S=6, A=3, n_term=1) -> Model:
    term = torch.zeros(S, dtype=torch.bool)
    term[S - n_term:] = True
    mu0 = torch.zeros(S, dtype=DT)
    mu0[:S - n_term] = torch.as_tensor(rng.dirichlet(np.ones(S - n_term)))
    return Model(torch.as_tensor(rng.dirichlet(np.ones(S), (S, A))), torch.as_tensor(rng.uniform(0, 1, (S, A))),
                 term, mu0)


def rand_pi(rng, S=6, A=3) -> torch.Tensor:
    return torch.as_tensor(rng.dirichlet(np.ones(A), S))


def cfg(**kw):
    d = yaml.safe_load(Path("configs/exploratory-study-0/base.yaml").read_text())
    return make_config(d | dict(exp="test", N=300, steps=30, every=10) | kw)


def test_kl_zero_for_identical_policies_and_nonnegative():
    rng = np.random.default_rng(0)
    M = rand_model(rng)
    for _ in range(20):
        pi, pi0 = rand_pi(rng), rand_pi(rng)
        assert kl_d(pi0, pi0, visits(pi0, M, G)) == 0.0
        assert ((pi * (pi.log() - pi0.log())).sum(-1) >= -1e-15).all()
        assert kl_d(pi, pi0, visits(pi, M, G)) >= 0.0


def test_identical_models_give_identical_returns_and_zero_gap():
    rng = np.random.default_rng(1)
    M, pi = rand_model(rng), rand_pi(rng)
    M2 = Model(*(x.clone() for x in M))
    assert value(pi, M, G) == value(pi, M2, G)
    assert all(v == 0 for v in gap_terms(pi, M2, M, G).values())


def test_value_and_visits_match_hand_calculation():
    # state 0: reward 1, stays w.p. p, else enters terminal state 1 (whose reward 5 is never collected)
    p = 0.7
    T = torch.zeros(2, 1, 2, dtype=DT)
    T[0, 0, 0], T[0, 0, 1], T[1, 0, 1] = p, 1 - p, 1.0
    M = Model(T, torch.tensor([[1.0], [5.0]], dtype=DT), torch.tensor([False, True]), torch.tensor([1.0, 0.0], dtype=DT))
    pi = torch.ones(2, 1, dtype=DT)
    assert float(value(pi, M, G)) == pytest.approx(1 / (1 - G * p))
    assert visits(pi, M, G).tolist() == pytest.approx([1 / (1 - G * p), 0.0])
    assert float(visits(pi, M, G, H=3)[0]) == pytest.approx(1 + G * p + (G * p) ** 2)
    assert float(visits(pi, M, 1.0)[0]) == pytest.approx(1 / (1 - p))           # undiscounted, sure termination


def test_occupancy_normalisation():
    rng = np.random.default_rng(2)
    M, pi = rand_model(rng, n_term=0), rand_pi(rng)
    assert float(occupancy(pi, M, G).sum()) == pytest.approx(1 / (1 - G))      # never terminates
    M = rand_model(rng, n_term=2)
    ones = Model(M.T, torch.ones_like(M.R), M.term, M.mu0)                      # E[sum_{t<tau} gamma^t]
    assert float(occupancy(pi, M, G).sum()) == pytest.approx(float(value(pi, ones, G)))
    assert float(occupancy(pi, M, G).sum()) < 1 / (1 - G)
    assert torch.allclose(visits(pi, M, G, H=2000), visits(pi, M, G))          # truncated sum -> linear solve


def test_terminal_states_are_absorbing_with_value_zero():
    rng = np.random.default_rng(3)
    M, pi = rand_model(rng, n_term=2), rand_pi(rng)
    T2, R2 = M.T.clone(), M.R.clone()
    T2[M.term] = torch.as_tensor(rng.dirichlet(np.ones(6), (2, 3)))
    R2[M.term] = 100.0
    assert float(value(pi, Model(T2, R2, M.term, M.mu0), G)) == pytest.approx(float(value(pi, M, G)))
    start = torch.zeros(6, dtype=DT)
    start[-1] = 1.0
    assert float(value(pi, M._replace(mu0=start), G)) == 0.0
    assert float(visits(pi, M._replace(mu0=start), G).sum()) == 0.0
    assert (values(pi, M, G)[M.term] == 0).all()


def test_policy_gradient_matches_finite_differences():
    rng = np.random.default_rng(4)
    M = rand_model(rng)
    logits = torch.as_tensor(rng.normal(size=(6, 3))).requires_grad_(True)
    value(logits.softmax(-1), M, G).backward()
    fd, h = torch.zeros(6, 3, dtype=DT), 1e-6
    for i in range(6):
        for j in range(3):
            l = logits.detach().clone()
            l[i, j] += h
            up = value(l.softmax(-1), M, G)
            l[i, j] -= 2 * h
            fd[i, j] = (up - value(l.softmax(-1), M, G)) / (2 * h)
    assert torch.allclose(logits.grad, fd, atol=1e-7)


def test_optimal_policy_is_a_ceiling():
    rng = np.random.default_rng(5)
    M = rand_model(rng)
    star = optimal_policy(M, G)
    J = float(value(star, M, G))
    assert all(float(value(rand_pi(rng), M, G)) <= J + 1e-10 for _ in range(200))
    V = values(star, M, G)
    assert torch.allclose(V[~M.term], (M.R + G * M.T @ V).max(1).values[~M.term])   # Bellman optimality


def test_return_gap_decomposition_sums_to_gap():
    rng = np.random.default_rng(6)
    for _ in range(30):
        M, pi = rand_model(rng), rand_pi(rng)
        Mh = Model(torch.as_tensor(rng.dirichlet(np.ones(6), (6, 3))), M.R + torch.as_tensor(rng.normal(0, .1, (6, 3))),
                   torch.as_tensor(rng.random(6) < 0.3), M.mu0)                  # also disagrees on terminal states
        t = gap_terms(pi, Mh, M, G)
        gap = float(value(pi, Mh, G) - value(pi, M, G))
        assert t["gap_reward"] + t["gap_transition"] + t["gap_termination"] == pytest.approx(gap, abs=1e-10)
        assert t["bellman_abs"] >= abs(gap) - 1e-12


def test_world_model_stays_frozen_during_optimisation():
    rng = np.random.default_rng(7)
    M, pi0 = rand_model(rng), rand_pi(rng)
    before = checksum(M.T, M.R, M.term.to(DT), M.mu0, pi0)
    for _ in policy_gradient(pi0, M, G, 1.0, 20, 5):
        pass
    assert checksum(M.T, M.R, M.term.to(DT), M.mu0, pi0) == before


def test_true_dynamics_never_reach_training():
    """With learned reward and termination, the model and every checkpoint depend on the data only: replacing the true
    maze by garbage after data collection changes nothing."""
    c = cfg(reward_model="learned", term_model="learned")
    m = make_env(c, 0)
    data = collect(m, behavior(m, c), c.N, c.data_episode_len, np.random.default_rng(0))
    rng = np.random.default_rng(8)
    fake = dataclasses.replace(m, T=rng.dirichlet(np.ones(len(m.mu0)), m.T.shape[:2]), r_next=rng.random(len(m.mu0)),
                               term=~m.term)
    Ma, Mb = fit(c, data, m), fit(c, data, fake)
    assert all(torch.equal(x, y) for x, y in zip(Ma, Mb))
    pi0 = torch.as_tensor(behavior(m, c), dtype=DT)
    pa, pb = ([p for _, p in policy_gradient(pi0, M, c.gamma, c.lr, c.steps, c.every)] for M in (Ma, Mb))
    assert all(torch.equal(x, y) for x, y in zip(pa, pb))


def test_seeds_are_independent_and_overridable():
    s = seeds(cfg(seed=0))
    assert len(set(s.values())) == 4 and s == seeds(cfg(seed=0)) and s != seeds(cfg(seed=1))
    assert seeds(cfg(seed=0, data_seed=7))["data"] == 7


def test_pipeline_controls_and_resume(tmp_path):
    out = {c: run(cfg(condition=c), tmp_path / c) for c in ("oracle", "fixed", "learned")}
    assert all((tmp_path / c / "done").exists() for c in out)
    assert out["oracle"].abs_gap.max() < 1e-9                                  # oracle: imagined == true
    assert len(out["fixed"]) == 1 and out["fixed"].step.iloc[0] == 0          # fixed: pi0 only
    first = out["learned"].iloc[0]
    assert first.d_true == 0 and first.d_model == 0 and first.gap_increase == 0
    assert (out["learned"].J_true <= out["learned"].ceiling + 1e-9).all()
    d = tmp_path / "learned"                                                  # resume: re-evaluate saved checkpoints
    before = pd.read_csv(d / "metrics.csv")
    (d / "metrics.csv").unlink()
    (d / "done").unlink()
    run(cfg(condition="learned"), d)
    pd.testing.assert_frame_equal(before, pd.read_csv(d / "metrics.csv"))
