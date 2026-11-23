"""
Pilot 0: world-model exploitation on FrozenLake 8x8.

Question: if we optimize a policy against a learned (imperfect) model of the
environment, does real return rise, peak and then fall while imagined return
keeps rising?

Pipeline (matches the step-by-step guide):
  1. Load the true transition model of FrozenLake 8x8 (slippery).
  2-3. Exact policy evaluation and value iteration on any model.
  4. Collect an offline dataset with an epsilon-greedy version of the optimal policy.
  5. Build a count-based world model from that dataset.
  6. Behavior-clone the starting policy pi_0 from the dataset.
  7. Soft (KL-regularized) value iteration in the learned model:
     pi_tau(a|s) ∝ pi_0(a|s) * exp(Q(s,a) / tau). Small tau = more pressure.
  8. Optimization pressure d = sqrt(KL(pi_tau || pi_0)), weighted by dataset states.
  9. Sweep tau, record d, real return J and imagined return J_hat, over several seeds.
 10. Plot J and J_hat against d.
 11. Control: use the true model as the "learned" model; J and J_hat must coincide.

Usage:
  python pilot0.py                      # experiment 1: N=2000, 5 seeds
  python pilot0.py --n 2000 10000       # compare two data sizes on one plot
  python pilot0.py --fill self          # self-loop instead of uniform for unseen pairs
"""

import argparse
import csv
import os

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp, rel_entr

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
N_STATES = 64
N_ACTIONS = 4
GAMMA = 0.99
START_STATE = 0
MAX_EPISODE_STEPS = 100            # same cap as the gymnasium time limit
TAUS = np.logspace(1, -3, 30)      # temperatures: 10 (stay near pi_0) -> 0.001 (greedy)
BC_SMOOTHING = 0.1                 # added to every action count when cloning pi_0
VI_TOL = 1e-10
VI_MAX_ITERS = 10_000


# ----------------------------------------------------------------------------
# Step 1: the true environment as arrays
# ----------------------------------------------------------------------------
def load_true_model():
    """Return P, R with shape (S, A, S) and a boolean terminal mask of length S."""
    env = gym.make("FrozenLake-v1", map_name="8x8", is_slippery=True).unwrapped
    P = np.zeros((N_STATES, N_ACTIONS, N_STATES))
    R = np.zeros((N_STATES, N_ACTIONS, N_STATES))
    for s in range(N_STATES):
        for a in range(N_ACTIONS):
            for prob, s_next, reward, _terminated in env.P[s][a]:
                # The same next state can appear twice (slipping into a wall),
                # so probabilities must be accumulated, not overwritten.
                P[s, a, s_next] += prob
                R[s, a, s_next] = reward
    tiles = env.desc.flatten()
    terminal = np.isin(tiles, [b"H", b"G"])
    assert np.allclose(P.sum(axis=2), 1.0), "every P[s, a] must sum to 1"
    return P, R, terminal


# ----------------------------------------------------------------------------
# Steps 2-3: exact evaluation and planning
# ----------------------------------------------------------------------------
def evaluate(pi, M, R):
    """Exact discounted value of policy pi from the start state under model M.

    The reward is always the TRUE reward R applied to M's predicted next states,
    so any gap between models comes from dynamics error only.
    """
    P_pi = np.einsum("sa,sat->st", pi, M)          # state -> next-state matrix
    r_pi = np.einsum("sa,sat,sat->s", pi, M, R)    # expected one-step reward
    V = np.linalg.solve(np.eye(N_STATES) - GAMMA * P_pi, r_pi)
    return V[START_STATE]


def q_values(M, R, V):
    """Q(s, a) = sum_s' M(s'|s,a) * (R(s,a,s') + gamma * V(s'))."""
    return np.einsum("sat,sat->sa", M, R + GAMMA * V[None, None, :])


def value_iteration(M, R):
    """Optimal deterministic policy (one-hot, shape (S, A)) for model M."""
    V = np.zeros(N_STATES)
    for _ in range(VI_MAX_ITERS):
        Q = q_values(M, R, V)
        V_new = Q.max(axis=1)
        if np.abs(V_new - V).max() < VI_TOL:
            V = V_new
            break
        V = V_new
    Q = q_values(M, R, V)
    return np.eye(N_ACTIONS)[Q.argmax(axis=1)]


# ----------------------------------------------------------------------------
# Step 4: offline data
# ----------------------------------------------------------------------------
def collect_data(P, terminal, behavior, n_transitions, rng):
    """Simulate episodes from the true model with the behavior policy.

    Returns transition counts C[s, a, s'], state visit counts, and a mask of
    the terminal states the data actually reached.
    """
    counts = np.zeros((N_STATES, N_ACTIONS, N_STATES))
    visits = np.zeros(N_STATES)
    reached_terminal = np.zeros(N_STATES, dtype=bool)
    n = 0
    while n < n_transitions:
        s = START_STATE
        for _ in range(MAX_EPISODE_STEPS):
            a = rng.choice(N_ACTIONS, p=behavior[s])
            s_next = rng.choice(N_STATES, p=P[s, a])
            counts[s, a, s_next] += 1
            visits[s] += 1
            n += 1
            if terminal[s_next]:
                reached_terminal[s_next] = True
                break
            if n >= n_transitions:
                break
            s = s_next
    return counts, visits, reached_terminal


# ----------------------------------------------------------------------------
# Steps 5-6: learned world model and starting policy
# ----------------------------------------------------------------------------
def build_model(counts, reached_terminal, fill="uniform"):
    """Count-based transition model with a choice of fill for unseen (s, a)."""
    totals = counts.sum(axis=2, keepdims=True)
    M = counts / np.maximum(totals, 1)
    unseen = totals[..., 0] == 0
    if fill == "uniform":
        M[unseen] = 1.0 / N_STATES          # jump anywhere, including the goal
    elif fill == "self":
        s_idx, a_idx = np.nonzero(unseen)
        M[s_idx, a_idx, s_idx] = 1.0        # stay put
    else:
        raise ValueError(f"unknown fill: {fill}")
    for s in np.flatnonzero(reached_terminal):
        M[s] = 0.0
        M[s, :, s] = 1.0                    # terminal states are absorbing
    assert np.allclose(M.sum(axis=2), 1.0)
    return M, int(unseen.sum())


def behavior_clone(counts):
    """pi_0(a|s) from action frequencies, smoothed so every action has mass."""
    action_counts = counts.sum(axis=2) + BC_SMOOTHING
    return action_counts / action_counts.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------
# Steps 7-8: KL-regularized optimization and the pressure measure
# ----------------------------------------------------------------------------
def soft_value_iteration(M, R, pi0, tau):
    """Policy maximizing return minus tau * KL(pi || pi_0) under model M.

    V(s) = tau * log sum_a pi_0(a|s) exp(Q(s,a)/tau), computed with logsumexp
    so small tau does not overflow. The policy is formed in log space.
    """
    V = np.zeros(N_STATES)
    for _ in range(VI_MAX_ITERS):
        Q = q_values(M, R, V)
        V_new = tau * logsumexp(Q / tau, b=pi0, axis=1)
        if np.abs(V_new - V).max() < VI_TOL:
            V = V_new
            break
        V = V_new
    Q = q_values(M, R, V)
    logits = np.log(pi0) + Q / tau
    log_pi = logits - logsumexp(logits, axis=1, keepdims=True)
    return np.exp(log_pi)


def pressure(pi, pi0, state_weights):
    """d = sqrt of the state-weighted KL(pi || pi_0)."""
    kl_per_state = rel_entr(pi, pi0).sum(axis=1)
    kl_per_state = np.clip(kl_per_state, 0.0, None)   # rounding can go slightly negative
    return float(np.sqrt(state_weights @ kl_per_state))


def sweep(M, R, P_true, pi0, state_weights):
    """For every tau: (d, real J, imagined J_hat)."""
    rows = []
    for tau in TAUS:
        pi = soft_value_iteration(M, R, pi0, tau)
        rows.append((tau, pressure(pi, pi0, state_weights),
                     evaluate(pi, P_true, R), evaluate(pi, M, R)))
    return rows


# ----------------------------------------------------------------------------
# Step 9: the experiment
# ----------------------------------------------------------------------------
def run(n_values, n_seeds, eps, fill, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    P, R, terminal = load_true_model()

    optimal = value_iteration(P, R)
    j_optimal = evaluate(optimal, P, R)
    j_random = evaluate(np.full((N_STATES, N_ACTIONS), 1 / N_ACTIONS), P, R)
    print(f"Optimal policy J = {j_optimal:.3f}   random policy J = {j_random:.4f}")

    behavior = (1 - eps) * optimal + eps / N_ACTIONS

    records = []          # one row per (model, N, seed, tau)
    control = None
    for n in n_values:
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            counts, visits, reached = collect_data(P, terminal, behavior, n, rng)
            M, n_unseen = build_model(counts, reached, fill)
            pi0 = behavior_clone(counts)
            weights = visits / visits.sum()
            for tau, d, j, j_hat in sweep(M, R, P, pi0, weights):
                records.append(dict(model="learned", N=n, seed=seed, tau=tau,
                                    d=d, J=j, J_hat=j_hat, unseen_pairs=n_unseen))
            # Step 11 control: same pi_0 and weights, true model in place of M.
            if control is None:
                control = sweep(P, R, P, pi0, weights)
                for tau, d, j, j_hat in control:
                    records.append(dict(model="true", N=n, seed=seed, tau=tau,
                                        d=d, J=j, J_hat=j_hat, unseen_pairs=0))

    csv_path = os.path.join(out_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {len(records)} rows to {csv_path}")

    # Average across seeds at each tau (the tau grid is identical for all seeds).
    curves = {}
    for n in n_values:
        rows = [r for r in records if r["model"] == "learned" and r["N"] == n]
        arr = np.array([[r["d"], r["J"], r["J_hat"]] for r in rows])
        arr = arr.reshape(n_seeds, len(TAUS), 3)
        curves[n] = dict(mean=arr.mean(axis=0), J_sd=arr[:, :, 1].std(axis=0))
        unseen = np.mean([r["unseen_pairs"] for r in rows])
        m = curves[n]["mean"]
        peak = m[:, 1].argmax()
        print(f"\nN = {n}  (mean unseen (s, a) pairs: {unseen:.0f} of {N_STATES * N_ACTIONS})")
        print(f"  pi_0 real J           = {m[0, 1]:.3f}")
        print(f"  peak real J           = {m[peak, 1]:.3f} at d* = {m[peak, 0]:.3f}")
        print(f"  at max pressure       : J = {m[-1, 1]:.3f}, J_hat = {m[-1, 2]:.3f}, d = {m[-1, 0]:.3f}")

    control = np.array([row[1:] for row in control])
    gap = np.abs(control[:, 1] - control[:, 2]).max()
    print(f"\nControl (true model): max |J - J_hat| = {gap:.2e}  (should be ~0)")
    print(f"Control: J rises from {control[0, 1]:.3f} to {control[-1, 1]:.3f} "
          f"(should approach the optimum {j_optimal:.3f} without dropping)")

    plot(curves, control, j_optimal, n_seeds, eps, fill, out_dir)


# ----------------------------------------------------------------------------
# Step 10: the plot
# ----------------------------------------------------------------------------
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]   # fixed categorical order, one per N
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot(curves, control, j_optimal, n_seeds, eps, fill, out_dir):
    fig, (ax, ax_c) = plt.subplots(
        1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
    fig.patch.set_facecolor(SURFACE)

    for i, (n, c) in enumerate(curves.items()):
        color = SERIES[i % len(SERIES)]
        m, sd = c["mean"], c["J_sd"]
        ax.fill_between(m[:, 0], m[:, 1] - sd, m[:, 1] + sd, color=color, alpha=0.12, lw=0)
        ax.plot(m[:, 0], m[:, 1], color=color, lw=2, label=f"Real J, N = {n:,}")
        ax.plot(m[:, 0], m[:, 2], color=color, lw=2, ls="--", label=f"Imagined Ĵ, N = {n:,}")
        peak = m[:, 1].argmax()
        ax.plot(m[peak, 0], m[peak, 1], "o", ms=8, color=color, mec=SURFACE, mew=2, zorder=5)
        ax.annotate(f"d* = {m[peak, 0]:.2f}", (m[peak, 0], m[peak, 1]),
                    textcoords="offset points", xytext=(6, -16), fontsize=9, color=INK)

    ax.axhline(j_optimal, color=INK_2, lw=1, ls=":")
    ax.text(ax.get_xlim()[1], j_optimal, "  best possible real J", va="bottom",
            ha="right", fontsize=9, color=INK_2)
    ax.set_xlabel("Optimization pressure d = √KL(π ‖ π₀)", color=INK, fontsize=10)
    ax.set_ylabel("Discounted return from start", color=INK, fontsize=10)
    ax.set_title(f"Learned model: real return peaks, imagined return keeps rising\n"
                 f"FrozenLake 8×8, ε = {eps}, {fill} fill, mean of {n_seeds} seeds "
                 f"(band = ±1 sd of J)", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    style_axes(ax)

    ax_c.plot(control[:, 0], control[:, 1], color=SERIES[0], lw=2, label="Real J")
    ax_c.plot(control[:, 0], control[:, 2], color=INK, lw=1.2, ls="--", label="Imagined Ĵ")
    ax_c.axhline(j_optimal, color=INK_2, lw=1, ls=":")
    ax_c.set_xlabel("d", color=INK, fontsize=10)
    ax_c.set_title("Control: true model as the model\n(lines must coincide)",
                   color=INK, fontsize=11, loc="left")
    ax_c.legend(frameon=False, fontsize=9, labelcolor=INK)
    style_axes(ax_c)

    fig.tight_layout()
    path = os.path.join(out_dir, "pilot0.png")
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    print(f"Saved plot to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pilot 0: world-model exploitation on FrozenLake")
    parser.add_argument("--n", type=int, nargs="+", default=[2000],
                        help="dataset sizes (transitions); several values share one plot")
    parser.add_argument("--seeds", type=int, default=5, help="datasets per N")
    parser.add_argument("--eps", type=float, default=0.2, help="behavior policy randomness")
    parser.add_argument("--fill", choices=["uniform", "self"], default="uniform",
                        help="model for unseen (s, a) pairs")
    parser.add_argument("--out", default="pilot0_results", help="output folder")
    args = parser.parse_args()
    run(args.n, args.seeds, args.eps, args.fill, args.out)