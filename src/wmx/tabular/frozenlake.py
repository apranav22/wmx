"""Exact tabular world-model exploitation on FrozenLake 8x8.

Setting (proposal Exp. 0):
  * True env: slippery FrozenLake 8x8 (intended move w.p. 1/3, each perpendicular w.p. 1/3).
  * Offline data: optimal policy + eps-random actions, N transitions.
  * World model: count-based MLE of P(s'|s,a); unseen (s,a) filled by `fill`.
    Reward function and terminal set are known, so all model error is dynamics error.
  * pi0: behaviour cloning on the same data (add-k smoothing, full support).
  * Optimisation in imagination: policy mirror descent / NPG,
        pi_{k+1}(a|s) ∝ pi_k(a|s) exp(eta * Qhat^{pi_k}(s,a)),
    with Qhat computed exactly in the learned model.
  * Every iterate is evaluated exactly in both the learned and the true MDP.

Optimisation pressure d = sqrt(KL(p_pi || p_pi0)) over trajectories in the true env;
dynamics terms cancel, leaving sum_t E_{s_t ~ pi, P}[KL(pi(.|s_t) || pi0(.|s_t))].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MAP_8x8 = [
    "SFFFFFFF",
    "FFFFFFFF",
    "FFFHFFFF",
    "FFFFFHFF",
    "FFFHFFFF",
    "FHHFFFHF",
    "FHFFHFHF",
    "FFFHFFFG",
]
LEFT, DOWN, RIGHT, UP = 0, 1, 2, 3
_MOVES = {LEFT: (0, -1), DOWN: (1, 0), RIGHT: (0, 1), UP: (-1, 0)}


@dataclass
class MDP:
    P: np.ndarray          # [S, A, S] transition probabilities
    r_sas: np.ndarray      # [S, A, S] reward on transition
    terminal: np.ndarray   # [S] bool, absorbing with zero reward
    start: int
    goal: int
    desc: list[str] = field(default_factory=list)

    @property
    def S(self) -> int:
        return self.P.shape[0]

    @property
    def A(self) -> int:
        return self.P.shape[1]

    def r_sa(self, P: np.ndarray | None = None) -> np.ndarray:
        P = self.P if P is None else P
        return (P * self.r_sas).sum(-1)


def make_frozenlake(desc: list[str] = MAP_8x8, slippery: bool = True, reward: str = "sparse",
                    gamma: float = 0.99, shaping: float = 0.1) -> MDP:
    nrow, ncol = len(desc), len(desc[0])
    S, A = nrow * ncol, 4
    flat = "".join(desc)
    terminal = np.array([c in "HG" for c in flat])
    start, goal = flat.index("S"), flat.index("G")

    def step(s: int, a: int) -> int:
        r, c = divmod(s, ncol)
        dr, dc = _MOVES[a]
        r, c = min(max(r + dr, 0), nrow - 1), min(max(c + dc, 0), ncol - 1)
        return r * ncol + c

    P = np.zeros((S, A, S))
    for s in range(S):
        for a in range(A):
            if terminal[s]:
                P[s, a, s] = 1.0
                continue
            outcomes = [(a - 1) % 4, a, (a + 1) % 4] if slippery else [a]
            for b in outcomes:
                P[s, a, step(s, b)] += 1.0 / len(outcomes)
    r_sas = np.zeros((S, A, S))
    r_sas[~terminal, :, goal] = 1.0
    if reward == "dense":
        # potential-based shaping (Ng et al. 1999): optimal policy unchanged
        gr, gc = divmod(goal, ncol)
        phi = np.array([-(abs(r - gr) + abs(c - gc)) / (nrow + ncol - 2)
                        for r, c in (divmod(x, ncol) for x in range(S))])
        phi[terminal] = 0.0
        sh = shaping * (gamma * phi[None, None, :] - phi[:, None, None])
        r_sas = r_sas + np.where(terminal[:, None, None], 0.0, sh)
    elif reward != "sparse":
        raise ValueError(reward)
    return MDP(P=P, r_sas=r_sas, terminal=terminal, start=start, goal=goal, desc=list(desc))


# ----------------------------------------------------------------------------- planning

def policy_eval(P: np.ndarray, r_sa: np.ndarray, pi: np.ndarray, gamma: float):
    """Exact infinite-horizon discounted V, Q."""
    S = P.shape[0]
    P_pi = np.einsum("sa,sat->st", pi, P)
    r_pi = (pi * r_sa).sum(1)
    V = np.linalg.solve(np.eye(S) - gamma * P_pi, r_pi)
    Q = r_sa + gamma * P @ V
    return V, Q


def value_iteration(P, r_sa, gamma, tol=1e-10, max_iter=100_000):
    V = np.zeros(P.shape[0])
    for _ in range(max_iter):
        Q = r_sa + gamma * P @ V
        V_new = Q.max(1)
        if np.abs(V_new - V).max() < tol:
            V = V_new
            break
        V = V_new
    Q = r_sa + gamma * P @ V
    return V, Q


def greedy(Q: np.ndarray) -> np.ndarray:
    pi = np.zeros_like(Q)
    pi[np.arange(Q.shape[0]), Q.argmax(1)] = 1.0
    return pi


def kl_rows(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, p * (np.log(p) - np.log(q)), 0.0)
    return t.sum(-1)


def rollout_stats(mdp: MDP, P: np.ndarray, pi: np.ndarray, pi0: np.ndarray,
                  gamma: float, T: int):
    """Exact finite-horizon (T-step, time limit) discounted return, trajectory KL to pi0,
    and the discounted state-action occupancy (normalised), under dynamics P."""
    S = mdp.S
    r_pi = (pi * mdp.r_sa(P)).sum(1)
    P_pi = np.einsum("sa,sat->st", pi, P)
    kl_s = np.where(mdp.terminal, 0.0, kl_rows(pi, pi0))
    mu = np.zeros(S)
    mu[mdp.start] = 1.0
    ret, kl, disc = 0.0, 0.0, 1.0
    occ = np.zeros(S)
    for _ in range(T):
        ret += disc * mu @ r_pi
        kl += mu @ kl_s
        occ += disc * mu * (~mdp.terminal)
        mu = mu @ P_pi
        disc *= gamma
    occ_sa = occ[:, None] * pi
    z = occ_sa.sum()
    return ret, kl, occ_sa / z if z > 0 else occ_sa


# ----------------------------------------------------------------------------- data/model

def collect(mdp: MDP, pi_beh: np.ndarray, N: int, rng: np.random.Generator, T: int = 200):
    s_l, a_l, sp_l, ep_l = [], [], [], []
    ep = 0
    cdf_P = mdp.P.cumsum(-1)
    cdf_pi = pi_beh.cumsum(-1)
    while len(s_l) < N:
        s = mdp.start
        for _ in range(T):
            a = int(np.searchsorted(cdf_pi[s], rng.random()))
            a = min(a, mdp.A - 1)
            sp = int(np.searchsorted(cdf_P[s, a], rng.random()))
            sp = min(sp, mdp.S - 1)
            s_l.append(s); a_l.append(a); sp_l.append(sp); ep_l.append(ep)
            s = sp
            if mdp.terminal[s] or len(s_l) >= N:
                break
        ep += 1
    return np.array(s_l), np.array(a_l), np.array(sp_l), np.array(ep_l)


def data_value(mdp: MDP, s, a, sp, ep, gamma: float) -> np.ndarray:
    """Model-free Monte-Carlo value of the behaviour policy from the dataset
    (mean discounted return-to-go per visited state; 0 for unvisited / terminal)."""
    r = mdp.r_sas[s, a, sp]
    G = np.zeros(len(s))
    g = 0.0
    for i in range(len(s) - 1, -1, -1):
        if i == len(s) - 1 or ep[i + 1] != ep[i]:
            g = 0.0
        g = r[i] + gamma * g
        G[i] = g
    V = np.zeros(mdp.S)
    cnt = np.zeros(mdp.S)
    np.add.at(V, s, G)
    np.add.at(cnt, s, 1.0)
    V = np.where(cnt > 0, V / np.maximum(cnt, 1), 0.0)
    V[mdp.terminal] = 0.0
    return V


def q_horizon(P, r_sa, pi, gamma, H, V_boot):
    """H-step model value expansion: H model steps under pi, then bootstrap V_boot."""
    V = V_boot
    for _ in range(H - 1):
        V = (pi * (r_sa + gamma * P @ V)).sum(1)
    return r_sa + gamma * P @ V


FILLS = ("uniform", "self", "hole")


def fit_model(mdp: MDP, s, a, sp, fill: str = "uniform"):
    """Count MLE. Terminal rows are known (absorbing). Returns P_hat, seen mask [S,A]."""
    S, A = mdp.S, mdp.A
    C = np.zeros((S, A, S))
    np.add.at(C, (s, a, sp), 1.0)
    n = C.sum(-1)
    seen = n > 0
    P_hat = np.where(seen[..., None], C / np.maximum(n, 1)[..., None], 0.0)
    unseen = ~seen & ~mdp.terminal[:, None]
    if fill == "uniform":
        P_hat[unseen] = 1.0 / S
    elif fill == "self":
        idx = np.argwhere(unseen)
        P_hat[idx[:, 0], idx[:, 1], idx[:, 0]] = 1.0
    elif fill == "hole":
        hole = int(np.flatnonzero(mdp.terminal & (np.arange(S) != mdp.goal))[0])
        P_hat[unseen] = 0.0
        P_hat[unseen, hole] = 1.0
    else:
        raise ValueError(fill)
    P_hat[mdp.terminal] = mdp.P[mdp.terminal]
    return P_hat, seen


def bc_policy(mdp: MDP, s, a, k: float = 0.1):
    C = np.zeros((mdp.S, mdp.A))
    np.add.at(C, (s, a), 1.0)
    C += k
    return C / C.sum(1, keepdims=True)


def weighted_quantile(x, w, q):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    if c[-1] <= 0:
        return float("nan")
    return float(np.interp(q * c[-1], c, x))


# ----------------------------------------------------------------------------- experiment

@dataclass
class Config:
    N: int = 2000
    seed: int = 0
    eps: float = 0.2           # random-action prob in behaviour policy
    fill: str = "uniform"
    gamma: float = 0.99
    T: int = 200               # episode time limit
    eta: float = 0.05          # mirror-descent step size
    iters: int = 4000
    n_log: int = 160           # log-spaced checkpoints
    bc_k: float = 0.1
    n_ens: int = 5             # bootstrap ensemble size
    dq: float = 0.9            # quantile for delta
    slippery: bool = True
    reward: str = "sparse"     # sparse | dense (potential shaping)
    H: int = 0                 # 0 = full model value; >0 = H-step expansion + data bootstrap
    lam: float = 0.0           # MOPO-style penalty: r - lam * ensemble disagreement
    boot: str = "data"         # H>0 bootstrap: data (behaviour MC value) | oracle (true V^pi)


def run(cfg: Config) -> list[dict]:
    rng = np.random.default_rng(cfg.seed)
    mdp = make_frozenlake(slippery=cfg.slippery, reward=cfg.reward, gamma=cfg.gamma)
    S, A = mdp.S, mdp.A
    r_true = mdp.r_sa()

    _, Qstar = value_iteration(mdp.P, r_true, cfg.gamma)
    pi_star = greedy(Qstar)
    pi_beh = (1 - cfg.eps) * pi_star + cfg.eps / A
    s, a, sp, ep = collect(mdp, pi_beh, cfg.N, rng, cfg.T)
    V_data = data_value(mdp, s, a, sp, ep, cfg.gamma)

    P_hat, seen = fit_model(mdp, s, a, sp, cfg.fill)
    r_hat = mdp.r_sa(P_hat)
    pi0 = bc_policy(mdp, s, a, cfg.bc_k)

    ens = []
    for _ in range(cfg.n_ens):
        idx = rng.integers(0, len(s), len(s))
        ens.append(fit_model(mdp, s[idx], a[idx], sp[idx], cfg.fill)[0])
    ens = np.stack(ens)
    ens_mean = ens.mean(0)
    dis_sa = 0.5 * np.abs(ens - ens_mean).sum(-1).mean(0)       # [S,A]
    dis_sa[mdp.terminal] = 0.0
    r_opt = r_hat - cfg.lam * dis_sa                             # reward the optimiser sees
    tv_sa = 0.5 * np.abs(P_hat - mdp.P).sum(-1)                  # [S,A]

    opt_ret, _, _ = rollout_stats(mdp, mdp.P, pi_star, pi0, cfg.gamma, cfg.T)
    nonterm = (~mdp.terminal)[:, None] & np.ones((1, A), bool)
    frac_seen = float(seen[nonterm].mean())

    log_at = set(np.unique(np.geomspace(1, cfg.iters, cfg.n_log).astype(int)).tolist()) | {0}
    rows = []
    pi = pi0.copy()
    for k in range(cfg.iters + 1):
        if k in log_at:
            R_true, kl_true, occ_true = rollout_stats(mdp, mdp.P, pi, pi0, cfg.gamma, cfg.T)
            R_img, kl_img, occ_img = rollout_stats(mdp, P_hat, pi, pi0, cfg.gamma, cfg.T)
            w = occ_img[nonterm]
            rows.append(dict(
                N=cfg.N, seed=cfg.seed, fill=cfg.fill, gamma=cfg.gamma, eps=cfg.eps,
                slippery=cfg.slippery, reward=cfg.reward, H=cfg.H, lam=cfg.lam, boot=cfg.boot,
                iter=k, d=float(np.sqrt(max(kl_true, 0.0))),
                d_img=float(np.sqrt(max(kl_img, 0.0))),
                R_true=float(R_true), R_img=float(R_img), R_opt=float(opt_ret),
                delta_q=weighted_quantile(tv_sa[nonterm], w, cfg.dq),
                delta_mean=float((tv_sa[nonterm] * w).sum()),
                delta_max=float(tv_sa[nonterm][w > 1e-12].max()) if (w > 1e-12).any() else 0.0,
                disagree=float((dis_sa[nonterm] * w).sum()),
                unseen_mass=float((w * ~seen[nonterm]).sum()),
                frac_seen=frac_seen,
            ))
        if k == cfg.iters:
            break
        if cfg.H > 0:
            V_boot = V_data if cfg.boot == "data" else policy_eval(mdp.P, r_true, pi, cfg.gamma)[0]
            Qh = q_horizon(P_hat, r_opt, pi, cfg.gamma, cfg.H, V_boot)
        else:
            _, Qh = policy_eval(P_hat, r_opt, pi, cfg.gamma)
        logits = np.log(pi) + cfg.eta * Qh
        logits -= logits.max(1, keepdims=True)
        pi = np.exp(logits)
        pi /= pi.sum(1, keepdims=True)
        pi = np.maximum(pi, 1e-300)
    return rows


# ----------------------------------------------------------------------------- best-of-n

def _open_loop_returns(mdp: MDP, P: np.ndarray, seqs: np.ndarray, gamma: float) -> np.ndarray:
    """Exact expected discounted return of open-loop action sequences [n, L] under P."""
    n, L = seqs.shape
    r_sa = mdp.r_sa(P)
    mu = np.zeros((n, mdp.S))
    mu[:, mdp.start] = 1.0
    R = np.zeros(n)
    disc = 1.0
    for t in range(L):
        a = seqs[:, t]
        R += disc * np.einsum("is,si->i", mu, r_sa[:, a])
        mu = np.einsum("is,sit->it", mu, P[:, a, :])
        disc *= gamma
    return R


def run_bon(cfg: Config, L: int = 100, M: int = 4096, reps: int = 4) -> list[dict]:
    """Sampling-based planning: draw M open-loop action sequences by rolling pi0 in the
    learned model, pick the best of n by imagined return, execute open-loop in the true env.
    KL(best-of-n || base) = log n - (n-1)/n (Gao et al. 2023), so d = sqrt of that."""
    rng = np.random.default_rng(cfg.seed)
    mdp = make_frozenlake(slippery=cfg.slippery, reward=cfg.reward, gamma=cfg.gamma)
    A = mdp.A
    _, Qstar = value_iteration(mdp.P, mdp.r_sa(), cfg.gamma)
    pi_beh = (1 - cfg.eps) * greedy(Qstar) + cfg.eps / A
    s, a, sp, _ = collect(mdp, pi_beh, cfg.N, rng, cfg.T)
    P_hat, _ = fit_model(mdp, s, a, sp, cfg.fill)
    pi0 = bc_policy(mdp, s, a, cfg.bc_k)
    cdf_pi0, cdf_P = pi0.cumsum(-1), P_hat.cumsum(-1)

    ns = 2 ** np.arange(0, int(np.log2(M)) + 1)
    acc = {int(n): [0.0, 0.0, 0] for n in ns}
    for _ in range(reps):
        seqs = np.zeros((M, L), dtype=int)
        st = np.full(M, mdp.start)
        for t in range(L):
            at = (cdf_pi0[st] < rng.random((M, 1))).sum(1).clip(max=A - 1)
            at = np.where(mdp.terminal[st], rng.integers(0, A, M), at)
            seqs[:, t] = at
            st = (cdf_P[st, at] < rng.random((M, 1))).sum(1).clip(max=mdp.S - 1)
        R_img = _open_loop_returns(mdp, P_hat, seqs, cfg.gamma)
        R_true = _open_loop_returns(mdp, mdp.P, seqs, cfg.gamma)
        for n in ns:
            blocks = R_img.reshape(-1, n)                      # M/n disjoint blocks
            idx = blocks.argmax(1) + np.arange(blocks.shape[0]) * n
            acc[int(n)][0] += R_img[idx].sum()
            acc[int(n)][1] += R_true[idx].sum()
            acc[int(n)][2] += len(idx)
    rows = []
    for n, (ri, rt, c) in acc.items():
        kl = np.log(n) - (n - 1) / n
        rows.append(dict(N=cfg.N, seed=cfg.seed, fill=cfg.fill, gamma=cfg.gamma, eps=cfg.eps,
                         slippery=cfg.slippery, reward=cfg.reward, n=n, iter=int(np.log2(n)),
                         d=float(np.sqrt(max(kl, 0.0))), R_img=ri / c, R_true=rt / c))
    return rows
