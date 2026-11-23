"""
Experiment 1b: same model error, different placement.

Question: at a fixed one-step model error delta, does WHERE the error sits
change how badly a policy optimized against the model exploits it?

Setup (reuses the FrozenLake pipeline in frozenLake.py):
  - The world model is the TRUE transition table with a controlled perturbation,
    not a model learned from data, so the error is known exactly.
  - For K chosen states, every action's next-state distribution is mixed with a
    point mass on a random state outside its support:
        M(.|s,a) = (1 - eta) P(.|s,a) + eta * 1[target]
    which makes TV(M(.|s,a), P(.|s,a)) exactly eta for every perturbed pair.
    So max TV error delta = eta and the mean TV error is identical across placements.
  - Placements (all K states, all non-terminal):
        on_path : most visited under the optimal policy
        rare    : least visited under both the optimal and behavior policies
        uniform : K states drawn at random
  - pi_0 and the KL state weights come from a behavior-cloned dataset, exactly as
    in frozenLake.py, and the same soft value iteration sweep traces J and J_hat vs d.

Outputs: results CSV (one row per run), summary CSV, and a figure.

Usage:
  python same_error.py                         # defaults below
  python same_error.py --etas 0.1 0.2 --seeds 10
"""

import argparse
import csv
import os
import time
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

import frozenLake as fl

PLACEMENTS = ["on_path", "rare", "uniform"]
K_STATES = 8
N_DATA = 10_000
BEHAVIOR_EPS = 0.2


# ----------------------------------------------------------------------------
# Shared quantities from the true environment
# ----------------------------------------------------------------------------
def values_all(pi, M, R):
    """Exact discounted value of pi at every state under model M."""
    P_pi = np.einsum("sa,sat->st", pi, M)
    r_pi = np.einsum("sa,sat,sat->s", pi, M, R)
    return np.linalg.solve(np.eye(fl.N_STATES) - fl.GAMMA * P_pi, r_pi)


def occupancy(pi, M):
    """Normalized discounted state visitation from the start state."""
    P_pi = np.einsum("sa,sat->st", pi, M)
    e0 = np.zeros(fl.N_STATES)
    e0[fl.START_STATE] = 1.0
    d = np.linalg.solve(np.eye(fl.N_STATES) - fl.GAMMA * P_pi.T, e0)
    return d / d.sum()


def setup():
    P, R, terminal = fl.load_true_model()
    optimal = fl.value_iteration(P, R)
    behavior = (1 - BEHAVIOR_EPS) * optimal + BEHAVIOR_EPS / fl.N_ACTIONS
    V_star = values_all(optimal, P, R)
    occ_opt = occupancy(optimal, P)
    occ_beh = occupancy(behavior, P)
    candidates = np.flatnonzero(~terminal)
    ranked_on_path = candidates[np.argsort(-occ_opt[candidates])]
    ranked_rare = candidates[np.argsort(occ_opt[candidates] + occ_beh[candidates])]
    return dict(P=P, R=R, terminal=terminal, optimal=optimal, behavior=behavior,
                V_star=V_star, occ_opt=occ_opt, candidates=candidates,
                fixed_sets={"on_path": ranked_on_path[:K_STATES],
                            "rare": ranked_rare[:K_STATES]},
                j_optimal=fl.evaluate(optimal, P, R))


# ----------------------------------------------------------------------------
# Perturbed model
# ----------------------------------------------------------------------------
def perturb(P, states, eta, rng):
    """Mix each (s, a) in `states` with a point mass outside its support."""
    M = P.copy()
    for s in states:
        for a in range(fl.N_ACTIONS):
            outside = np.flatnonzero(P[s, a] == 0)
            target = rng.choice(outside)
            M[s, a] = (1 - eta) * P[s, a]
            M[s, a, target] += eta
    assert np.allclose(M.sum(axis=2), 1.0)
    return M


def tv_per_pair(M, P):
    return 0.5 * np.abs(M - P).sum(axis=2)


# ----------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------
_CTX = None


def _init(ctx):
    global _CTX
    _CTX = ctx


def run_one(job):
    eta, placement, seed = job
    c = _CTX
    P, R = c["P"], c["R"]

    # pi_0 and KL weights: identical to frozenLake.py (dataset of N_DATA transitions).
    data_rng = np.random.default_rng(seed)
    counts, visits, _ = fl.collect_data(P, c["terminal"], c["behavior"], N_DATA, data_rng)
    pi0 = fl.behavior_clone(counts)
    weights = visits / visits.sum()

    # Error placement and perturbation targets use their own stream so the dataset
    # (and pi_0) is identical across placements for a given seed.
    err_rng = np.random.default_rng(10_000 + seed)
    if placement == "uniform":
        states = err_rng.choice(c["candidates"], K_STATES, replace=False)
    else:
        states = c["fixed_sets"][placement]
    M = perturb(P, states, eta, err_rng)

    tv = tv_per_pair(M, P)
    # Value-weighted error: how much the model's one-step prediction misstates the
    # true optimal value of the next state, at each perturbed pair (signed: + = optimistic).
    v_err = np.einsum("sat,t->sa", M - P, c["V_star"])
    pi0_occ = occupancy(pi0, P)
    v_err_pi0 = float(np.sum(pi0_occ[:, None] * pi0 * np.clip(v_err, 0, None)))
    v_err_max = float(np.clip(v_err, 0, None).max())

    rows = fl.sweep(M, R, P, pi0, weights)
    arr = np.array([r[1:] for r in rows])            # columns: d, J, J_hat
    peak = int(arr[:, 1].argmax())
    return dict(
        eta=eta, placement=placement, seed=seed,
        tv_max=float(tv.max()), tv_mean=float(tv.mean()),
        v_err_pi0=v_err_pi0, v_err_max=v_err_max,
        J_pi0=float(arr[0, 1]), J_peak=float(arr[peak, 1]), d_star=float(arr[peak, 0]),
        J_final=float(arr[-1, 1]), Jhat_final=float(arr[-1, 2]), d_final=float(arr[-1, 0]),
        collapse=float(arr[peak, 1] - arr[-1, 1]),
        has_peak=bool(arr[-1, 1] < arr[peak, 1] - 0.01),
        curve=arr,
    )


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(etas, n_seeds, workers, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    ctx = setup()
    print(f"Optimal J = {ctx['j_optimal']:.3f}")
    for name, st in ctx["fixed_sets"].items():
        print(f"{name:8s} states: {sorted(st.tolist())}  "
              f"(optimal-policy occupancy {ctx['occ_opt'][st].sum():.3f})")

    jobs = [(eta, pl, seed) for eta in etas for pl in PLACEMENTS for seed in range(n_seeds)]
    t0 = time.time()
    with Pool(workers, initializer=_init, initargs=(ctx,)) as pool:
        results = pool.map(run_one, jobs, chunksize=4)
    print(f"{len(results)} runs in {time.time() - t0:.0f}s")

    # Control: eta = 0 must give J == J_hat.
    _init(ctx)
    ctrl = run_one((0.0, "uniform", 0))
    gap = np.abs(ctrl["curve"][:, 1] - ctrl["curve"][:, 2]).max()
    print(f"Control (eta = 0): max |J - J_hat| = {gap:.2e}")

    # Per-run CSV
    keys = [k for k in results[0] if k != "curve"]
    with open(os.path.join(out_dir, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in keys})

    # Summary
    summary = []
    print(f"\n{'eta':>5} {'placement':>9} {'tv_max':>7} {'tv_mean':>8} {'d*':>13} "
          f"{'J_peak':>13} {'J_final':>13} {'collapse':>13} {'peak%':>6}")
    for eta in etas:
        for pl in PLACEMENTS:
            rs = [r for r in results if r["eta"] == eta and r["placement"] == pl]
            def ms(key):
                v = np.array([r[key] for r in rs], dtype=float)
                return v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            row = dict(eta=eta, placement=pl,
                       tv_max=np.mean([r["tv_max"] for r in rs]),
                       tv_mean=np.mean([r["tv_mean"] for r in rs]),
                       peak_frac=np.mean([r["has_peak"] for r in rs]))
            for key in ["d_star", "J_peak", "J_final", "collapse", "v_err_pi0"]:
                row[key], row[key + "_se"] = ms(key)
            summary.append(row)
            print(f"{eta:5.2f} {pl:>9} {row['tv_max']:7.3f} {row['tv_mean']:8.4f} "
                  f"{row['d_star']:6.3f}±{row['d_star_se']:.3f} "
                  f"{row['J_peak']:6.3f}±{row['J_peak_se']:.3f} "
                  f"{row['J_final']:6.3f}±{row['J_final_se']:.3f} "
                  f"{row['collapse']:6.3f}±{row['collapse_se']:.3f} "
                  f"{100 * row['peak_frac']:5.0f}%")
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    # Does raw TV or value-weighted error track exploitation?
    print("\nSpearman correlation with collapse (all runs, eta > 0):")
    collapse = np.array([r["collapse"] for r in results])
    regret = ctx["j_optimal"] - np.array([r["J_final"] for r in results])
    for key in ["tv_mean", "v_err_pi0", "v_err_max"]:
        x = np.array([r[key] for r in results])
        rc = spearmanr(x, collapse).statistic
        rr = spearmanr(x, regret).statistic
        print(f"  {key:10s}: rho(collapse) = {rc:+.2f}   rho(final regret) = {rr:+.2f}")
    print("Within each eta (tv_mean constant), value-weighted error vs collapse:")
    for eta in etas:
        sub = [r for r in results if r["eta"] == eta]
        x = np.array([r["v_err_pi0"] for r in sub])
        y = np.array([r["collapse"] for r in sub])
        print(f"  eta = {eta:.2f}: rho = {spearmanr(x, y).statistic:+.2f}")

    np.savez(os.path.join(out_dir, "curves.npz"),
             keys=np.array([(r["eta"], PLACEMENTS.index(r["placement"]), r["seed"]) for r in results]),
             curves=np.stack([r["curve"] for r in results]))
    plot(results, ctx, etas, out_dir)


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
COLORS = {"on_path": "#2a78d6", "rare": "#eb6834", "uniform": "#1baf7a"}
LABELS = {"on_path": "on optimal path", "rare": "rarely visited", "uniform": "uniform random"}


def plot(results, ctx, etas, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.patch.set_facecolor(fl.SURFACE)

    # (a) mean J vs d at the middle eta, per placement
    ax = axes[0]
    eta_show = etas[len(etas) // 2]
    for pl in PLACEMENTS:
        curves = np.stack([r["curve"] for r in results
                           if r["eta"] == eta_show and r["placement"] == pl])
        m = curves.mean(axis=0)
        ax.plot(m[:, 0], m[:, 1], color=COLORS[pl], lw=2, label=f"Real J, {LABELS[pl]}")
        ax.plot(m[:, 0], m[:, 2], color=COLORS[pl], lw=1.4, ls="--")
    ax.axhline(ctx["j_optimal"], color=fl.INK_2, lw=1, ls=":")
    ax.set_xlabel("Optimization pressure d", color=fl.INK)
    ax.set_ylabel("Discounted return", color=fl.INK)
    ax.set_title(f"Same error (TV = {eta_show}), different placement\n"
                 f"solid = real J, dashed = imagined Ĵ", color=fl.INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fl.style_axes(ax)

    # (b) final regret vs eta per placement
    ax = axes[1]
    for pl in PLACEMENTS:
        means, ses = [], []
        for eta in etas:
            v = np.array([ctx["j_optimal"] - r["J_final"] for r in results
                          if r["eta"] == eta and r["placement"] == pl])
            means.append(v.mean())
            ses.append(v.std(ddof=1) / np.sqrt(len(v)))
        ax.errorbar(etas, means, yerr=ses, color=COLORS[pl], marker="o", lw=2,
                    capsize=3, label=LABELS[pl])
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(etas)
    ax.set_xticklabels([str(e) for e in etas])
    ax.set_xlabel("One-step TV error δ (identical across placements)", color=fl.INK)
    ax.set_ylabel("Regret at max pressure (J* − J)", color=fl.INK)
    ax.set_title("Exploitation damage vs error size", color=fl.INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fl.style_axes(ax)

    # (c) value-weighted error vs collapse
    ax = axes[2]
    for pl in PLACEMENTS:
        sub = [r for r in results if r["placement"] == pl]
        ax.scatter([r["v_err_pi0"] for r in sub], [r["collapse"] for r in sub],
                   s=14, alpha=0.6, color=COLORS[pl], label=LABELS[pl])
    ax.set_xscale("symlog", linthresh=1e-4)
    ax.set_xlabel("Value-weighted optimistic error (π₀ occupancy)", color=fl.INK)
    ax.set_ylabel("Collapse (J_peak − J_final)", color=fl.INK)
    ax.set_title("Does value-weighted error predict collapse?", color=fl.INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fl.style_axes(ax)

    fig.tight_layout()
    path = os.path.join(out_dir, "same_error.png")
    fig.savefig(path, dpi=160, facecolor=fl.SURFACE)
    print(f"Saved plot to {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Same model error, different placement")
    p.add_argument("--etas", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4])
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default="reports/same_error")
    a = p.parse_args()
    main(a.etas, a.seeds, a.workers, a.out)
