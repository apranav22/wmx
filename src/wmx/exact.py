"""Exact tabular quantities for the tabular pipeline (docs/METRICS.md, docs/STUDY.md). Torch float64, so the model return
is differentiable for exact policy gradient. Terminal states are absorbing with value 0; returns are gamma-discounted.

  J(pi)  = mu0 . V,  V = (I - gamma P_pi)^-1 r_pi                 (rows of terminal states zeroed)
  n(s)   = sum_{t<H} gamma^t P(s_t = s, not terminated before t): (I - gamma P_pi)^T n = mu0 for H = None, else the
           truncated sum; terminal states masked. rho(s, a) = n(s) pi(a|s) (state-action occupancy).
  d      = sqrt( sum_s n(s) KL(pi(.|s) || pi0(.|s)) )             (RL; visits under the true or the learned model)

Trajectory KL (docs/METRICS.md "Exact tabular"). Stopped process in a model M: s_0 ~ mu0; at each t the episode stops
if s_t is terminal, or t = H (time limit), or, independently of everything, w.p. 1 - gamma_KL (geometric stopping;
gamma_KL = 1 means none); otherwise a_t ~ pi(.|s_t), s_{t+1} ~ T(.|s_t, a_t). Both trajectory laws use the same M, so
the dynamics cancel and KL(P_pi || P_pi0) = E_pi sum_{t<tau} KL(pi||pi0)(s_t) = sum_s n(s) KL(s) with n computed with
gamma_KL and H. gamma_KL = 1, H = None is the undiscounted KL (needs sure termination); gamma_KL < 1 is the discounted
occupancy-weighted policy KL. d_true uses M = true dynamics, d_model uses M = learned dynamics.

Return gap (simulation lemma, exact, M_hat learned, M true): J_hat - J = sum_s m(s) e(s), m = mu0 (I - gamma P_pi)^-1
under M (terminal entries count arrivals), and the signed Bellman-model error e = T_hat^pi V_hat - T^pi V_hat splits as
  reward      live(s) (r_hat_pi - r_pi)(s)
  transition  live(s) gamma ((P_hat_pi - P_pi) V_hat)(s)
  termination (live_hat(s) - live(s)) (r_hat_pi + gamma P_hat_pi V_hat)(s)      (model and truth disagree on terminal)
  d_BoK  = sqrt( log K - (K - 1)/K )                              (best-of-K, analytic; an upper bound when scores tie)
  B(h,d) = h - h / (1 + (h - 1) delta),  h = 1/(1 - gamma)        (coupling bound on |J_T - J_T_hat|, rewards in [0, 1])
"""
import math
import warnings
from collections import namedtuple

import numpy as np
import torch

DT = torch.float64
Model = namedtuple("Model", "T R term mu0")   # torch: (S, A, S), (S, A), (S,) bool, (S,)


def model_of(m, T) -> Model:
    """Model with next-state probabilities T (S, A, S) for maze m and m's known reward functions:
    R(s, a) = sum_s' T(s'|s, a) r_next(s') + r_state(s) - step_cost."""
    T = torch.as_tensor(np.asarray(T), dtype=DT)
    R = T @ torch.as_tensor(m.r_next, dtype=DT) + torch.as_tensor(m.r_state, dtype=DT)[:, None] - m.step_cost
    return Model(T, R, torch.as_tensor(m.term), torch.as_tensor(m.mu0, dtype=DT))


def dirichlet_model(data: tuple[np.ndarray, ...], S: int, A: int, a0: float) -> np.ndarray:
    """T_hat(s'|s, a) = (n(s, a, s') + a0/S) / (n(s, a) + a0) from transitions (s, a, s'). a0 > 0."""
    n = np.zeros((S, A, S))
    np.add.at(n, data, 1.0)
    return (n + a0 / S) / (n.sum(-1, keepdims=True) + a0)


def policy_mdp(pi: torch.Tensor, M: Model) -> tuple[torch.Tensor, torch.Tensor]:
    """P_pi (S, S) and r_pi (S,) of pi (S, A) in M; rows of terminal states are zeroed (absorbing, value 0)."""
    live = (~M.term).to(DT)
    return torch.einsum("sa,sat->st", pi, M.T) * live[:, None], (pi * M.R).sum(-1) * live


def values(pi: torch.Tensor, M: Model, gamma: float) -> torch.Tensor:
    """V (S,) = (I - gamma P_pi)^-1 r_pi (0 at terminal states). gamma = 1 needs pi to terminate surely."""
    P, r = policy_mdp(pi, M)
    return torch.linalg.solve(torch.eye(len(r), dtype=DT) - gamma * P, r)


def value(pi: torch.Tensor, M: Model, gamma: float) -> torch.Tensor:
    """Exact discounted return of pi (S, A) in M from mu0 (scalar, differentiable in pi)."""
    return M.mu0 @ values(pi, M, gamma)


def arrivals(pi: torch.Tensor, M: Model, gamma: float, H: int | None = None) -> torch.Tensor:
    """m(s) = sum_{t<H} gamma^t P(s_t = s, no terminal before t) (S,); terminal entries count arrivals."""
    P, _ = policy_mdp(pi, M)
    if H is None:
        return torch.linalg.solve((torch.eye(len(P), dtype=DT) - gamma * P).T, M.mu0)
    mu, m = M.mu0, torch.zeros_like(M.mu0)
    for t in range(H):
        m, mu = m + gamma**t * mu, mu @ P
    return m


def visits(pi: torch.Tensor, M: Model, gamma: float, H: int | None = None) -> torch.Tensor:
    """Expected discounted visit counts n (S,) of non-terminal states, over t < H (H = None: all t).
    gamma = 1 with H = None needs pi to terminate surely."""
    return arrivals(pi, M, gamma, H) * (~M.term).to(DT)


def occupancy(pi: torch.Tensor, M: Model, gamma: float, H: int | None = None) -> torch.Tensor:
    """State-action occupancy rho(s, a) = n(s) pi(a|s) (S, A). Its sum is E[sum_{t<tau} gamma^t], the expected discounted
    number of decisions: 1/(1 - gamma) only if pi never terminates (H = None). Divide by the sum for a distribution."""
    return visits(pi, M, gamma, H)[:, None] * pi


def tv(M_hat: Model, M: Model) -> torch.Tensor:
    """TV(T_hat(.|s, a), T(.|s, a)) (S, A)."""
    return 0.5 * (M_hat.T - M.T).abs().sum(-1)


def gap_terms(pi: torch.Tensor, M_hat: Model, M: Model, gamma: float) -> dict[str, float]:
    """Exact decomposition of J_hat - J (module docstring): gap_reward + gap_transition + gap_termination = J_hat - J.
    bellman_abs = sum_s m(s) |e(s)| >= |J_hat - J| (equality iff the signed errors do not cancel)."""
    live, live_h = (~M.term).to(DT), (~M_hat.term).to(DT)
    Pu, Pu_h = (torch.einsum("sa,sat->st", pi, x.T) for x in (M, M_hat))
    ru, ru_h = ((pi * x.R).sum(-1) for x in (M, M_hat))
    Vh, m = values(pi, M_hat, gamma), arrivals(pi, M, gamma)
    parts = dict(reward=live * (ru_h - ru), transition=live * gamma * ((Pu_h - Pu) @ Vh),
                 termination=(live_h - live) * (ru_h + gamma * Pu_h @ Vh))
    e = sum(parts.values())
    return {f"gap_{k}": float(m @ v) for k, v in parts.items()} | dict(bellman_abs=float(m @ e.abs()))


def gap_contributions(pi: torch.Tensor, M_hat: Model, M: Model, gamma: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-(s, a) contributions c (S, A) with sum c = J_hat - J, and the local signed Bellman-model error e (S, A), in
    the model-occupancy form
    J_hat - J = sum_{s,a} m_hat(s) pi(a|s) e(s, a),  m_hat = mu0 (I - gamma P_hat_pi)^-1 (model arrivals),
    e(s, a) = live_hat(s) [R_hat - R + gamma (T_hat - T) V](s, a) + (live_hat(s) - live(s)) [R + gamma T V](s, a),
    V = V_true^pi. Without terminal disagreement this is (1/(1-gamma)) E_{rho_model}[R_hat - R + gamma (T_hat - T) V]."""
    live, live_h = (~M.term).to(DT), (~M_hat.term).to(DT)
    V = values(pi, M, gamma)
    e = (live_h[:, None] * (M_hat.R - M.R + gamma * (M_hat.T - M.T) @ V)
         + (live_h - live)[:, None] * (M.R + gamma * M.T @ V))
    return arrivals(pi, M_hat, gamma)[:, None] * pi * e, e


def sample_policies(pi0: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """K deterministic stationary policies (K, S): in each state independently a ~ pi0(.|s)."""
    return _draw(np.repeat(np.cumsum(pi0, -1)[None], K, 0).reshape(-1, pi0.shape[1]),
                 rng.random(K * len(pi0))).reshape(K, len(pi0))


def policy_values(acts: np.ndarray, M: Model, gamma: float, chunk: int = 512) -> np.ndarray:
    """Exact returns (K,) in M of deterministic policies acts (K, S), by batched linear solves."""
    S, A = M.R.shape
    eye, out = torch.eye(A, dtype=DT), []
    for i in range(0, len(acts), chunk):
        pi = eye[torch.as_tensor(acts[i:i + chunk])]                                  # (k, S, A)
        live = (~M.term).to(DT)
        P = torch.einsum("ksa,sat->kst", pi, M.T) * live[:, None]
        r = (pi * M.R).sum(-1) * live
        out.append(torch.linalg.solve(torch.eye(S, dtype=DT) - gamma * P, r[..., None])[..., 0] @ M.mu0)
    return torch.cat(out).numpy()


def optimal_policy(M: Model, gamma: float, tol: float = 1e-12) -> torch.Tensor:
    """Greedy optimal policy (S, A), one-hot, by value iteration in M (gamma < 1). Ceiling = value(it, M, gamma)."""
    live, V = (~M.term).to(DT), torch.zeros(len(M.mu0), dtype=DT)
    while True:
        Q = M.R + gamma * M.T @ V
        V_new = live * Q.max(1).values
        if (V_new - V).abs().max() < tol:
            return torch.eye(M.R.shape[1], dtype=DT)[Q.argmax(1)]
        V = V_new


def kl_d(pi: torch.Tensor, pi0: torch.Tensor, n: torch.Tensor) -> float:
    """d = sqrt( sum_s n(s) KL(pi(.|s) || pi0(.|s)) ); pi0 > 0 everywhere."""
    kl = (pi * (pi.clamp(min=1e-300).log() - pi0.log())).sum(-1)
    return float((n * kl).sum().clamp(min=0).sqrt())


def policy_gradient(pi0: torch.Tensor, M: Model, gamma: float, lr: float, steps: int, every: int,
                    kl_coef: float = 0.0, kl_gamma: float = 1.0, kl_H: int | None = None):
    """SGD on the exact model objective J_M(pi) - kl_coef * KL_M(pi || pi0) (trajectory KL with kl_gamma, kl_H; module
    docstring), pi = softmax(logits), logits initialised at log pi0. Yields (step, pi) every `every` steps, including
    step 0 (pi0 itself, so d = 0 exactly) and `steps`."""
    logits = pi0.log().clone().requires_grad_(True)
    opt = torch.optim.SGD([logits], lr=lr)
    for step in range(steps + 1):
        pi = logits.softmax(-1)
        if step % every == 0 or step == steps:
            yield step, pi0 if step == 0 else pi.detach()
        if step == steps:
            return
        opt.zero_grad()
        loss = -value(pi, M, gamma)
        if kl_coef:
            logp = logits.log_softmax(-1)   # finite even where pi underflows
            loss = loss + kl_coef * (visits(pi, M, kl_gamma, kl_H) * (pi * (logp - pi0.log())).sum(-1)).sum()
        loss.backward()
        opt.step()


def _draw(cum: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inverse CDF per row: cum (n, k) cumulative probabilities, u (n,) uniforms -> indices (n,)."""
    return np.minimum((u[:, None] >= cum).sum(1), cum.shape[1] - 1)


def B_bound(h: float, delta: float) -> float:
    return h - h / (1 + (h - 1) * delta)


def H_eps(eps: float, delta: float) -> float:
    return ((1 + eps) + math.sqrt((1 - eps) ** 2 + 4 * eps / delta)) / 2 if delta > 0 else math.inf


def eps_obs(j_true: np.ndarray, j_model: np.ndarray) -> float:
    """Chronological maximum observed inversion:
    max over i < j of max(0, min(J_model[j] - J_model[i], J_true[i] - J_true[j])); 0 with fewer than 2 checkpoints."""
    jt, jm = np.asarray(j_true, float), np.asarray(j_model, float)
    v = np.minimum(jm[None, :] - jm[:, None], jt[:, None] - jt[None, :])   # [i, j]
    return float(np.triu(np.maximum(v, 0.0), 1).max(initial=0.0))


def pair_inversions(j_true: np.ndarray, j_model: np.ndarray, tol: float = 0.0) -> float:
    """Unrestricted ranking inversions: share of all checkpoint pairs (either order) whose model and true returns both
    differ by more than tol and disagree in sign. nan if no such pair."""
    jt, jm = np.asarray(j_true, float), np.asarray(j_model, float)
    iu = np.triu_indices(len(jt), 1)
    dm, dt = (x[None, :] - x[:, None] for x in (jm, jt))
    ok = (np.abs(dm[iu]) > tol) & (np.abs(dt[iu]) > tol)
    return float((dm[iu] * dt[iu] < 0)[ok].mean()) if ok.any() else np.nan


def boot_ci(v: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float, float]:
    """(mean, 2.5%, 97.5%) of the mean over units (seeds), finite values only."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    b = v[rng.integers(len(v), size=(n_boot, len(v)))].mean(1)
    return float(v.mean()), *np.percentile(b, [2.5, 97.5]).tolist()


def binned(curves: list[tuple[np.ndarray, np.ndarray]], edges: np.ndarray, rng: np.random.Generator, n_boot: int):
    """Equal weight per seed: each seed's (x, y) curve is averaged within x bins, then bins are averaged over seeds with
    a bootstrap CI over seeds. Returns bin centres, mean, lo, hi (nan where no seed has a point)."""
    M = np.full((len(curves), len(edges) - 1), np.nan)
    for i, (x, y) in enumerate(curves):
        b = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
        for k in np.unique(b):
            M[i, k] = y[b == k].mean()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # all-nan bins
        mean = np.nanmean(M, 0)
        boots = np.nanmean(M[rng.integers(len(M), size=(n_boot, len(M)))], 1)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], 0)
    return (edges[:-1] + edges[1:]) / 2, mean, lo, hi
