"""Analyse FrozenLake exploitation sweeps: Gao-form fits, scaling with N, unseen-fill
ablation, safe-horizon check, and ensemble-disagreement stopping.

  python analysis/frozenlake_fit.py   # reads results/frozenlake/{main,fill,gamma}.csv
Writes reports/frozenlake/{*.png, cells.csv, summary.md}.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "frozenlake"
OUT = ROOT / "reports" / "frozenlake"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e6e5e0"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95",
       "#104281", "#0d366b"]
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})
DROP_RULE = 0.2   # proposal pass rule: true return falls >=20% below its peak


def f_log(d, a, b):   # RL-form, Gao et al.
    return d * (a - b * np.log(d))


def f_quad(d, a, b):  # BoN-form, Gao et al.
    return d * (a - b * d)


def fit(f, d, y):
    m = d > 1e-6
    try:
        (a, b), _ = curve_fit(f, d[m], y[m], p0=(0.1, 0.05), maxfev=20000)
    except Exception:
        return dict(a=np.nan, b=np.nan, r2=np.nan, dstar=np.nan)
    resid = y[m] - f(d[m], a, b)
    r2 = 1 - (resid ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum()
    if f is f_log:
        dstar = np.exp(a / b - 1) if b > 0 else np.inf
    else:
        dstar = a / (2 * b) if b > 0 else np.inf
    return dict(a=a, b=b, r2=r2, dstar=dstar)


def per_seed(df):
    """One row per run: peak, d*, final, gap, delta at pi0 and at peak."""
    out = []
    for key, g in df.groupby(["fill", "gamma", "N", "seed"]):
        g = g.sort_values("iter")
        i = g.R_true.values.argmax()
        R0, Rp, Rf = g.R_true.iloc[0], g.R_true.iloc[i], g.R_true.iloc[-1]
        out.append(dict(zip(["fill", "gamma", "N", "seed"], key),
                        R0=R0, R_peak=Rp, R_final=Rf, R_opt=g.R_opt.iloc[0],
                        dstar=g.d.iloc[i], d_final=g.d.iloc[-1],
                        img_final=g.R_img.iloc[-1], gap_peak=g.R_img.iloc[i] - Rp,
                        gap_final=g.R_img.iloc[-1] - Rf,
                        exploited=(Rp - Rf) >= DROP_RULE * Rp,
                        drop_frac=(Rp - Rf) / max(Rp - R0, 1e-9),
                        delta0=g.delta_q.iloc[0], delta_peak=g.delta_q.iloc[i],
                        frac_seen=g.frac_seen.iloc[0]))
    return pd.DataFrame(out)


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def mean_curve(g, col, grid):
    ys = []
    for _, h in g.groupby("seed"):
        h = h.sort_values("iter")
        d = np.maximum.accumulate(h.d.values)
        y = np.interp(grid, d, h[col].values, right=np.nan)
        ys.append(y)
    Y = np.array(ys)
    n = np.sum(~np.isnan(Y), 0)
    m = np.nanmean(Y, 0)
    s = np.nanstd(Y, 0, ddof=1) / np.sqrt(np.maximum(n, 1))
    m[n < max(3, 0.8 * len(ys))] = np.nan
    return m, s


# ----------------------------------------------------------------------------- main sweep

def analyse_main(df, lines):
    df = df[(df.fill == "uniform") & (df.gamma == 0.99)]
    Ns = sorted(df.N.unique())
    seeds = per_seed(df)
    cells = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    fig2, ax2 = plt.subplots(2, 4, figsize=(12, 5.2), sharex=True)
    for j, N in enumerate(Ns):
        g = df[df.N == N].copy()
        g["dR"] = g.R_true - g.groupby("seed").R_true.transform("first")
        fl, fq = fit(f_log, g.d.values, g.dR.values), fit(f_quad, g.d.values, g.dR.values)
        s = seeds[seeds.N == N]
        grid = np.linspace(0, np.quantile(g.groupby("seed").d.max(), 0.2), 200)
        mR, _ = mean_curve(g, "R_true", grid)
        ok = ~np.isnan(mR)
        ml, mq = fit(f_log, grid[ok], mR[ok] - mR[0]), fit(f_quad, grid[ok], mR[ok] - mR[0])
        cells.append(dict(N=int(N), n_seeds=len(s), mlog_r2=ml["r2"], mquad_r2=mq["r2"],
                          mlog_dstar=ml["dstar"], mquad_dstar=mq["dstar"], frac_seen=s.frac_seen.mean(),
                          R0=s.R0.mean(), R_peak=s.R_peak.mean(), R_peak_se=se(s.R_peak),
                          R_final=s.R_final.mean(), R_opt=s.R_opt.mean(),
                          img_final=s.img_final.mean(),
                          dstar=s.dstar.mean(), dstar_se=se(s.dstar),
                          gap_peak=s.gap_peak.mean(), gap_final=s.gap_final.mean(),
                          frac_exploited=s.exploited.mean(), delta0=s.delta0.mean(),
                          log_a=fl["a"], log_b=fl["b"], log_r2=fl["r2"], log_dstar=fl["dstar"],
                          quad_a=fq["a"], quad_b=fq["b"], quad_r2=fq["r2"],
                          quad_dstar=fq["dstar"]))
        col = SEQ[min(2 + j, len(SEQ) - 1)]
        for ax, c, lab in [(axes[0], "R_true", "true"), (axes[1], "R_img", "imagined")]:
            m, sd = mean_curve(g, c, grid)
            ax.plot(grid, m, color=col, label=f"N={N:,}")
            ax.fill_between(grid, m - sd, m + sd, color=col, alpha=0.18, lw=0)
        a = ax2.flat[j]
        a.scatter(g.d, g.dR, s=2, color=INK2, alpha=0.15, lw=0)
        xx = np.linspace(1e-3, g.d.max(), 200)
        a.plot(xx, f_log(xx, fl["a"], fl["b"]), color=CAT[0], label=f"d(α−β log d)  R²={fl['r2']:.2f}")
        a.plot(xx, f_quad(xx, fq["a"], fq["b"]), color=CAT[1], ls="--",
               label=f"d(α−βd)  R²={fq['r2']:.2f}")
        a.set_title(f"N={N:,}", fontsize=9, color=INK)
        a.legend(fontsize=6.5, loc="lower left")
        if j % 4 == 0:
            a.set_ylabel("true return − R(π0)")
        if j >= 4:
            a.set_xlabel("d = √KL(π‖π0)")
    R_opt = seeds.R_opt.mean()
    for ax, t in zip(axes, ["True return", "Imagined return (learned model)"]):
        ax.axhline(R_opt, color=INK2, ls=":", lw=1)
        ax.text(ax.get_xlim()[1] if False else 0.02, R_opt + 0.01, "true optimum", color=INK2,
                fontsize=7, transform=ax.get_yaxis_transform())
        ax.set_title(t, color=INK, fontsize=10)
        ax.set_xlabel("optimisation pressure d = √KL(π‖π0)")
    axes[0].set_ylabel("discounted return (mean ± SE, 30 seeds)")
    axes[1].legend(fontsize=7, ncol=2, loc="lower right")
    fig.suptitle("FrozenLake 8×8: policies optimised in a frozen count model", color=INK)
    fig.savefig(OUT / "curves.png"); fig2.suptitle("Gao functional forms, pooled seeds",
                                                   color=INK); fig2.savefig(OUT / "fits.png")
    plt.close("all")
    cells = pd.DataFrame(cells)

    # scaling figure
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    fig.subplots_adjust(wspace=0.3)
    x = cells.N
    exm = cells.frac_exploited >= 0.5
    ax[0].errorbar(x, cells.dstar, cells.dstar_se, color=CAT[0], marker="o", ms=4,
                   label="empirical (argmax)")
    ax[0].plot(x[exm], cells.log_dstar[exm], color=CAT[1], marker="s", ms=4, ls="--",
               label="from log-form fit (exploited cells)")
    ax[0].set_ylabel("d*"); ax[0].legend(fontsize=7)
    ax[1].errorbar(x, cells.R_peak, cells.R_peak_se, color=CAT[0], marker="o", ms=4,
                   label="peak true")
    ax[1].plot(x, cells.R_final, color=CAT[1], marker="s", ms=4, label="true at end")
    ax[1].plot(x, cells.img_final, color=CAT[2], marker="^", ms=4, label="imagined at end")
    ax[1].plot(x, cells.R0, color=INK2, lw=1, ls=":", label="π0")
    ax[1].axhline(R_opt, color=INK2, lw=1, ls="--", label="true optimum")
    ax[1].set_ylabel("discounted return")
    ax[1].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax[2].plot(x, cells.frac_exploited, color=CAT[0], marker="o", ms=4)
    ax[2].set_ylabel("fraction exploited (≥20% drop)")
    ax[2].set_ylim(-0.05, 1.05)
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("offline transitions N")
    fig.suptitle("Scaling with data (uniform unseen fill, γ=0.99)", color=INK)
    fig.savefig(OUT / "scaling.png"); plt.close(fig)

    # power-law fit of empirical d* over cells where most seeds exploit; extrapolation test
    ex = cells[cells.frac_exploited >= 0.5]
    pl = None
    if len(ex) >= 4:
        tr, ho = ex.iloc[:-1], ex.iloc[-1]
        k, c = np.polyfit(np.log(tr.N), np.log(tr.dstar), 1)
        pred = np.exp(c) * ho.N ** k
        kp, cp = np.polyfit(np.log(tr.N), np.log(tr.R_peak - tr.R0), 1)
        predp = np.exp(cp) * ho.N ** kp + ho.R0
        pl = dict(k=k, holdout_N=int(ho.N), pred=pred, obs=ho.dstar, obs_se=ho.dstar_se,
                  kp=kp, predp=predp, obsp=ho.R_peak, obsp_se=ho.R_peak_se)
    return cells, seeds, pl


# ----------------------------------------------------------------------------- ablation

def analyse_fill(df, main):
    df = pd.concat([df, main[main.N.isin(df.N.unique())]])
    s = per_seed(df[df.gamma == 0.99])
    t = s.groupby(["fill", "N"]).agg(R_peak=("R_peak", "mean"), dstar=("dstar", "mean"),
                                     dstar_se=("dstar", se), R_final=("R_final", "mean"),
                                     img_final=("img_final", "mean"),
                                     frac_exploited=("exploited", "mean")).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
    for i, f in enumerate(["uniform", "self", "hole"]):
        u = t[t.fill == f]
        if u.empty:
            continue
        ax[0].errorbar(u.N, u.dstar, u.dstar_se, color=CAT[i], marker="o", ms=4, label=f)
        ax[1].plot(u.N, u.img_final, color=CAT[i], marker="o", ms=4, label=f"{f}: imagined")
        ax[1].plot(u.N, u.R_final, color=CAT[i], marker="o", ms=4, ls="--",
                   label=f"{f}: true")
    ax[0].set_ylabel("d*"); ax[1].set_ylabel("return at end of optimisation")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("offline transitions N"); a.legend(fontsize=7)
    fig.suptitle("Unseen-transition fill ablation", color=INK)
    fig.savefig(OUT / "fill_ablation.png"); plt.close(fig)
    return t


# ----------------------------------------------------------------------------- safe horizon

def analyse_gamma(df, main):
    df = pd.concat([df, main])
    s = per_seed(df[df.fill == "uniform"])
    c = s.groupby(["gamma", "N"]).agg(delta0=("delta0", "mean"),
                                      delta_peak=("delta_peak", "mean"),
                                      dropm=("drop_frac", "mean"),
                                      frac_exploited=("exploited", "mean")).reset_index()
    c["H_eff"] = 1 / (1 - c.gamma)
    c["x"] = c.H_eff * np.sqrt(c.delta0)
    rho_x = spearmanr(c.x, c.dropm).correlation
    rho_d = spearmanr(c.delta0, c.dropm).correlation
    rho_h2 = spearmanr(c.H_eff ** 2 * c.delta0, c.dropm).correlation  # same ranking as x
    rho_h1 = spearmanr(c.H_eff * c.delta0, c.dropm).correlation
    gs = sorted(c.gamma.unique())
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    thr = {}
    for i, g in enumerate(gs):
        u = c[c.gamma == g].sort_values("x")
        lab = f"γ={g} (1/(1−γ)={1 / (1 - g):.0f})"
        ax[0].plot(u.delta0, u.frac_exploited, color=CAT[i], marker="o", ms=4, label=lab)
        ax[1].plot(u.x, u.frac_exploited, color=CAT[i], marker="o", ms=4, label=lab)
        # x at which fraction exploited crosses 0.5 (interpolated, increasing x)
        y = u.frac_exploited.values
        xs = u.x.values
        cross = np.nan
        for k in range(len(y) - 1):
            if (y[k] - 0.5) * (y[k + 1] - 0.5) <= 0 and y[k] != y[k + 1]:
                cross = xs[k] + (0.5 - y[k]) * (xs[k + 1] - xs[k]) / (y[k + 1] - y[k])
                break
        thr[g] = cross
    ax[0].set_xscale("log"); ax[0].set_xlabel("δ (90th-pct one-step TV on π0's imagined states)")
    ax[1].set_xscale("log"); ax[1].set_xlabel("(1/(1−γ))·√δ   [theory: exploit when > √ε]")
    for a in ax:
        a.set_ylabel("fraction of seeds exploited"); a.legend(fontsize=7); a.set_ylim(-0.05, 1.05)
    fig.suptitle("Safe-horizon check: do γ curves collapse on H·√δ?", color=INK)
    fig.savefig(OUT / "safe_horizon.png"); plt.close(fig)
    return c, dict(rho_x=rho_x, rho_d=rho_d, rho_h1=rho_h1, rho_h2=rho_h2, thr=thr)


# ----------------------------------------------------------------------------- disagreement

def analyse_disagreement(df):
    """Stop at argmax_k R_img(k) - lam * U(k) (no real rollouts). Tune lam on N=2000,
    report regret vs oracle peak on every N, against 'optimise to the end' and 'stay at pi0'."""
    df = df[(df.fill == "uniform") & (df.gamma == 0.99)]
    runs = {k: g.sort_values("iter") for k, g in df.groupby(["N", "seed"])}

    def regret(lam, keys):
        r = []
        for k in keys:
            g = runs[k]
            i = np.argmax(g.R_img.values - lam * g.disagree.values)
            r.append(g.R_true.max() - g.R_true.values[i])
        return np.mean(r)

    lams = np.geomspace(1e-2, 1e6, 97)
    tune = [k for k in runs if k[0] == 2000]
    lam = lams[np.argmin([regret(l, tune) for l in lams])]
    rows = []
    for N in sorted(df.N.unique()):
        keys = [k for k in runs if k[0] == N]
        rows.append(dict(N=N, regret_disagree=regret(lam, keys),
                         regret_end=np.mean([runs[k].R_true.max() - runs[k].R_true.values[-1]
                                             for k in keys]),
                         regret_pi0=np.mean([runs[k].R_true.max() - runs[k].R_true.values[0]
                                             for k in keys])))
    return lam, pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report

def fmt(x, p=3):
    return "—" if pd.isna(x) else (f"{x:.{p}f}" if abs(x) < 1e4 else f"{x:.2e}")


def main():
    main_df = pd.read_csv(RES / "main.csv")
    lines = ["# FrozenLake 8×8 world-model exploitation — results", ""]
    cells, seeds, pl = analyse_main(main_df, lines)
    cells.to_csv(OUT / "cells.csv", index=False)
    lines += [
        "Setup: slippery FrozenLake 8×8, γ=0.99, 200-step limit. Data = optimal policy + 20% "
        "random actions. Count-MLE dynamics, unseen (s,a) → uniform next state; reward and "
        "terminals known (all error is dynamics error). π0 = BC (add-0.1). Optimiser = policy "
        "mirror descent in the frozen model (η=0.05). Every iterate evaluated exactly in both "
        "MDPs. d = √(Σ_t E KL(π‖π0)) on true-env trajectories. 30 seeds per cell.", "",
        "## Main sweep", "",
        "| N | seen (s,a) | R(π0) | peak true | d* (±SE) | true at end | imagined at end | "
        "exploited | R² log / quad (pooled seeds) | R² log / quad (seed-mean curve) |",
        "|" + "---|" * 10]
    for _, r in cells.iterrows():
        lines.append(f"| {int(r.N):,} | {r.frac_seen:.2f} | {fmt(r.R0)} | {fmt(r.R_peak)} | "
                     f"{fmt(r.dstar, 2)} ± {fmt(r.dstar_se, 2)} | {fmt(r.R_final)} | "
                     f"{fmt(r.img_final)} | {r.frac_exploited:.2f} | {fmt(r.log_r2, 2)} / "
                     f"{fmt(r.quad_r2, 2)} | {fmt(r.mlog_r2, 2)} / {fmt(r.mquad_r2, 2)} |")
    lines += ["", f"True optimum (discounted): {fmt(cells.R_opt.iloc[0])}.", ""]
    if pl:
        lines += [f"Power law over exploited cells (holding out N={pl['holdout_N']:,}): "
                  f"d* ∝ N^{pl['k']:.2f}; predicted d*={pl['pred']:.2f}, observed "
                  f"{pl['obs']:.2f} ± {pl['obs_se']:.2f}. Peak gain (R_peak−R0) ∝ "
                  f"N^{pl['kp']:.2f}; predicted peak {pl['predp']:.3f}, observed "
                  f"{pl['obsp']:.3f} ± {pl['obsp_se']:.3f}.", ""]
    if (RES / "fill.csv").exists():
        t = analyse_fill(pd.read_csv(RES / "fill.csv"), main_df)
        lines += ["## Unseen-fill ablation", "",
                  "| fill | N | peak true | d* | true at end | imagined at end | exploited |",
                  "|" + "---|" * 7]
        for _, r in t.sort_values(["N", "fill"]).iterrows():
            lines.append(f"| {r.fill} | {int(r.N):,} | {fmt(r.R_peak)} | {fmt(r.dstar, 2)} | "
                         f"{fmt(r.R_final)} | {fmt(r.img_final)} | {r.frac_exploited:.2f} |")
        lines.append("")
    if (RES / "gamma.csv").exists():
        c, st = analyse_gamma(pd.read_csv(RES / "gamma.csv"), main_df)
        c.to_csv(OUT / "safe_horizon_cells.csv", index=False)
        lines += ["## Safe-horizon check", "",
                  "Theory predicts exploitation once the effective horizon exceeds √(ε/δ), "
                  "i.e. when (1/(1−γ))·√δ > √ε. If so, the fraction of exploited seeds "
                  "should collapse onto one curve in x = (1/(1−γ))·√δ across γ, with a "
                  "common threshold.", "",
                  f"Spearman(drop, x) = {st['rho_x']:.2f}; Spearman(drop, δ alone) = "
                  f"{st['rho_d']:.2f}; Spearman(drop, Hδ) = {st['rho_h1']:.2f}.", "",
                  "50%-exploited threshold in x per γ (a constant threshold supports the "
                  "theory; it implies √ε): " + ", ".join(
                      f"γ={g}: {fmt(v, 2)}" for g, v in st["thr"].items()), ""]
    lam, dr = analyse_disagreement(main_df)
    lines += ["## Does ensemble disagreement find d* without real rollouts?", "",
              f"Rule: stop at argmax_k [R_img(k) − λ·U(k)], U = bootstrap-ensemble TV "
              f"disagreement on imagined occupancy; λ={lam:.3g} tuned on N=2,000 only. "
              "Regret = peak true return − true return at the stopping point.", "",
              "| N | regret: disagreement rule | regret: optimise to end | regret: stay at π0 |",
              "|---|---|---|---|"]
    for _, r in dr.iterrows():
        lines.append(f"| {int(r.N):,} | {fmt(r.regret_disagree)} | {fmt(r.regret_end)} | "
                     f"{fmt(r.regret_pi0)} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
