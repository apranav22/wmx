"""Follow-up FrozenLake experiments:
  1. safe horizon via H-step model value expansion (oracle / data bootstrap)
  2. MOPO-style disagreement penalty: shift the law or only delay the peak?
  3. best-of-n open-loop planning: which Gao form?
  4. mechanisms: stochasticity, data coverage (eps), dense reward
  5. per-seed: does one-step error / disagreement explain seed-to-seed spread?

  python analysis/frozenlake_next.py [results_dir]
Writes reports/frozenlake/next_*.png and next_summary.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozenlake_fit import (CAT, INK, INK2, SEQ, DROP_RULE, f_log, f_quad, fit,  # noqa: E402
                            fmt, mean_curve, se)

ROOT = Path(__file__).resolve().parents[1]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "frozenlake"
OUT = ROOT / "reports" / "frozenlake"
OUT.mkdir(parents=True, exist_ok=True)


def load(*names):
    dfs = []
    for n in names:
        for f in sorted(RES.glob(f"{n}.csv")):
            dfs.append(pd.read_csv(f))
    df = pd.concat(dfs, ignore_index=True)
    for c, v in dict(slippery=True, reward="sparse", H=0, lam=0.0, boot="none").items():
        if c not in df:
            df[c] = v
        df[c] = df[c].fillna(v)
    return df


def per_seed(df, keys):
    out = []
    for key, g in df.groupby(keys + ["seed"]):
        g = g.sort_values("iter")
        i = g.R_true.values.argmax()
        R0, Rp, Rf = g.R_true.iloc[0], g.R_true.iloc[i], g.R_true.iloc[-1]
        row = dict(zip(keys + ["seed"], key if isinstance(key, tuple) else (key,)))
        row.update(R0=R0, R_peak=Rp, R_final=Rf, dstar=g.d.iloc[i], img_final=g.R_img.iloc[-1],
                   exploited=(Rp - Rf) >= DROP_RULE * max(Rp, 1e-9) and Rp > 1e-3,
                   drop_frac=(Rp - Rf) / max(Rp - R0, 1e-9))
        for c in ["delta_q", "delta_mean", "disagree", "frac_seen", "unseen_mass"]:
            if c in g:
                row[c + "0"] = g[c].iloc[0]
        out.append(row)
    return pd.DataFrame(out)


def cell_fit(g):
    grid = np.linspace(0, np.quantile(g.groupby("seed").d.max(), 0.2), 200)
    m, _ = mean_curve(g, "R_true", grid)
    ok = ~np.isnan(m)
    return fit(f_log, grid[ok], m[ok] - m[0]), fit(f_quad, grid[ok], m[ok] - m[0])


# ----------------------------------------------------------------------------- 1. horizon

def horizon(lines):
    df = load("horizon")
    s = per_seed(df, ["boot", "N", "H"])
    c = s.groupby(["boot", "N", "H"]).agg(frac=("exploited", "mean"), dropm=("drop_frac", "mean"),
                                         dstar=("dstar", "mean"), peak=("R_peak", "mean"),
                                         end=("R_final", "mean"),
                                         delta0=("delta_q0", "mean")).reset_index()
    c["x"] = c.H * np.sqrt(c.delta0)
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.4))
    lines += ["## 1. Safe horizon: H-step model rollouts at fixed γ=0.99", "",
              "Optimiser uses H model steps then bootstraps: *oracle* = true V^π of the current "
              "policy (isolates H steps of model error — the theorem's setting); *data* = "
              "behaviour-policy Monte-Carlo value from the dataset (deployable). 20 seeds.", "",
              "Theory: exploitation iff H > √(ε/δ) ⇒ the exploited fraction collapses onto "
              "H·√δ, and the H at which it crosses 50% scales as δ^(−1/2).", ""]
    for r, b in enumerate(["oracle", "data"]):
        u = c[c.boot == b]
        Ns = sorted(u.N.unique())
        for j, N in enumerate(Ns):
            v = u[u.N == N].sort_values("H")
            col = SEQ[2 + 2 * j]
            ax[r, 0].plot(v.H, v.frac, color=col, marker="o", ms=4,
                          label=f"N={N:,} (δ={v.delta0.iloc[0]:.3f})")
            ax[r, 1].plot(v.x, v.frac, color=col, marker="o", ms=4, label=f"N={N:,}")
        ax[r, 0].set_title(f"{b} bootstrap", color=INK, fontsize=9)
        ax[r, 1].set_title(f"{b} bootstrap: collapse on H·√δ?", color=INK, fontsize=9)
        for a in ax[r]:
            a.set_xscale("log"); a.set_ylim(-0.05, 1.05); a.set_ylabel("fraction exploited")
            a.legend(fontsize=6.5)
        ax[r, 0].set_xlabel("model rollout horizon H"); ax[r, 1].set_xlabel("H·√δ")
        rho_x = spearmanr(u.x, u.dropm).correlation
        rho_h = spearmanr(u.H, u.dropm).correlation
        rho_d = spearmanr(u.delta0, u.dropm).correlation
        lines += [f"**{b}**: Spearman(drop, H·√δ)={rho_x:.2f}, (drop, H)={rho_h:.2f}, "
                  f"(drop, δ)={rho_d:.2f}.", "",
                  "| N | δ | " + " | ".join(f"H={h}" for h in sorted(u.H.unique())) + " |",
                  "|" + "---|" * (2 + u.H.nunique())]
        for N in Ns:
            v = u[u.N == N].sort_values("H")
            lines.append(f"| {N:,} | {v.delta0.iloc[0]:.3f} | " + " | ".join(
                f"{f:.2f} ({p:.3f}→{e:.3f})" for f, p, e in zip(v.frac, v.peak, v.end)) + " |")
        lines += ["", "Cells: fraction exploited (mean peak true → mean true at end).", ""]
    fig.suptitle("Safe-horizon test with decoupled rollout horizon (γ=0.99)", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "next_horizon.png"); plt.close(fig)
    return c


# ----------------------------------------------------------------------------- 2. MOPO

def mopo(lines):
    base = load("main")
    base = base[base.N.isin([500, 2000, 10000])]
    df = pd.concat([base, load("mopo_*")], ignore_index=True)
    s = per_seed(df, ["N", "lam"])
    rows = []
    for (N, lam), g in df.groupby(["N", "lam"]):
        fl, fq = cell_fit(g)
        u = s[(s.N == N) & (s.lam == lam)]
        rows.append(dict(N=N, lam=lam, peak=u.R_peak.mean(), peak_se=se(u.R_peak),
                         end=u.R_final.mean(), img_end=u.img_final.mean(),
                         dstar=u.dstar.mean(), frac=u.exploited.mean(), R0=u.R0.mean(),
                         a=fl["a"], b=fl["b"], r2=fl["r2"], qr2=fq["r2"]))
    c = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for j, N in enumerate(sorted(c.N.unique())):
        u = c[c.N == N].sort_values("lam")
        x = u.lam.replace(0, u.lam[u.lam > 0].min() / 3)
        col = CAT[j]
        ax[0].errorbar(x, u.peak, u.peak_se, color=col, marker="o", ms=4, label=f"N={N:,} peak")
        ax[0].plot(x, u.end, color=col, marker="s", ms=4, ls="--", label=f"N={N:,} end")
        ax[1].plot(x, u.dstar, color=col, marker="o", ms=4, label=f"N={N:,}")
        ax[2].plot(x, u.frac, color=col, marker="o", ms=4, label=f"N={N:,}")
    ax[0].set_ylabel("true return"); ax[1].set_ylabel("d*"); ax[2].set_ylabel("fraction exploited")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("penalty λ  (λ=0 plotted at left edge)")
        a.legend(fontsize=6.5)
    fig.suptitle("Disagreement penalty r − λU during optimisation", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "next_mopo.png"); plt.close(fig)
    lines += ["## 2. MOPO-style penalty: new law or delayed peak?", "",
              "| N | λ | R(π0) | peak true | true at end | imagined at end | d* | exploited | "
              "log-form α, β (R²) |", "|" + "---|" * 9]
    for _, r in c.sort_values(["N", "lam"]).iterrows():
        lines.append(f"| {int(r.N):,} | {r.lam:g} | {fmt(r.R0)} | {fmt(r.peak)} | {fmt(r.end)} | "
                     f"{fmt(r.img_end)} | {fmt(r.dstar, 2)} | {r.frac:.2f} | "
                     f"{fmt(r.a)}, {fmt(r.b)} ({fmt(r.r2, 2)}) |")
    lines.append("")
    return c


# ----------------------------------------------------------------------------- 3. BoN

def bon(lines):
    df = load("bon_*")
    rl = load("main")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    lines += ["## 3. Best-of-n open-loop planning", "",
              "Sample n open-loop action sequences by rolling π0 in the model; execute the "
              "imagined-best one open-loop in the true env. d = √(log n − (n−1)/n). "
              "n = 1…4096, 20 seeds × 2 draws of 4096.", "",
              "| N | true return n=1 → peak (n at peak) → n=4096 | imagined n=1 → 4096 | "
              "R² log / quad | peak inside n≤4096? |", "|---|---|---|---|---|"]
    out = []
    for j, N in enumerate(sorted(df.N.unique())):
        g = df[df.N == N].groupby("n").agg(d=("d", "first"), t=("R_true", "mean"),
                                            ts=("R_true", se), i=("R_img", "mean")).reset_index()
        col = SEQ[2 + 2 * j]
        ax[0].errorbar(g.d, g.t, g.ts, color=col, marker="o", ms=3, label=f"N={N:,}")
        ax[1].plot(g.d, g.i, color=col, marker="o", ms=3, label=f"N={N:,}")
        y = g.t.values - g.t.values[0]
        fl, fq = fit(f_log, g.d.values, y), fit(f_quad, g.d.values, y)
        k = g.t.values.argmax()
        inside = k < len(g) - 1 and (g.t.values[k] - g.t.values[-1]) > 2 * g.ts.values[-1]
        lines.append(f"| {N:,} | {g.t.iloc[0]:.4f} → {g.t.iloc[k]:.4f} (n={int(g.n.iloc[k])}) → "
                     f"{g.t.iloc[-1]:.4f} | {g.i.iloc[0]:.4f} → {g.i.iloc[-1]:.4f} | "
                     f"{fmt(fl['r2'], 2)} / {fmt(fq['r2'], 2)} | {'yes' if inside else 'no'} |")
        out.append(dict(N=N, log_r2=fl["r2"], quad_r2=fq["r2"], peak_inside=inside))
    ax[0].set_title("True return (open-loop execution)", color=INK, fontsize=9)
    ax[1].set_title("Imagined return", color=INK, fontsize=9)
    for a in ax:
        a.set_xlabel("d = √(log n − (n−1)/n)"); a.legend(fontsize=7)
    ax[0].set_ylabel("discounted return (mean ± SE)")
    fig.suptitle("Best-of-n planning in the learned model", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "next_bon.png"); plt.close(fig)
    lines.append("")
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- 4. mechanisms

def mechanisms(lines):
    base = load("main")
    base = base[base.N.isin([500, 2000, 10000, 50000])].assign(variant="base (slippery, ε=0.2, sparse)")
    det = load("mech_det").assign(variant="deterministic dynamics")
    eps = load("mech_eps")
    eps["variant"] = eps.eps.map(lambda e: f"behaviour ε={e:g}")
    dense = load("mech_dense").assign(variant="dense (shaped) reward")
    df = pd.concat([base, det, eps, dense], ignore_index=True)
    s = per_seed(df, ["variant", "N"])
    c = s.groupby(["variant", "N"]).agg(R0=("R0", "mean"), peak=("R_peak", "mean"),
                                        end=("R_final", "mean"), img=("img_final", "mean"),
                                        dstar=("dstar", "mean"), frac=("exploited", "mean"),
                                        delta0=("delta_q0", "mean"),
                                        seen=("frac_seen0", "mean")).reset_index()
    order = ["base (slippery, ε=0.2, sparse)", "deterministic dynamics", "behaviour ε=0",
             "behaviour ε=0.5", "behaviour ε=1", "dense (shaped) reward"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, v in enumerate(order):
        u = c[c.variant == v].sort_values("N")
        if u.empty:
            continue
        ax[0].plot(u.N, u.frac, color=CAT[i], marker="o", ms=4, label=v)
        ax[1].plot(u.N, (u.peak - u.end) / u.peak.clip(lower=1e-9), color=CAT[i], marker="o",
                   ms=4, label=v)
    ax[0].set_ylabel("fraction exploited"); ax[1].set_ylabel("relative drop (peak−end)/peak")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("offline transitions N"); a.legend(fontsize=6.5)
    fig.suptitle("Mechanisms", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "next_mechanisms.png"); plt.close(fig)
    lines += ["## 4. Mechanisms", "",
              "| variant | N | seen (s,a) | δ | R(π0) | peak true | true at end | imagined at end | "
              "d* | exploited |", "|" + "---|" * 10]
    for v in order:
        for _, r in c[c.variant == v].sort_values("N").iterrows():
            lines.append(f"| {v} | {int(r.N):,} | {r.seen:.2f} | {r.delta0:.3f} | {fmt(r.R0)} | "
                         f"{fmt(r.peak)} | {fmt(r.end)} | {fmt(r.img)} | {fmt(r.dstar, 2)} | "
                         f"{r.frac:.2f} |")
    lines.append("")
    return c


# ----------------------------------------------------------------------------- 5. per-seed

def per_seed_regression(lines):
    s = per_seed(load("main"), ["N"])
    feats = ["delta_q0", "delta_mean0", "disagree0", "frac_seen0", "unseen_mass0", "R0"]
    lines += ["## 5. What explains seed-to-seed spread? (main sweep, within-N)", "",
              "Spearman correlation computed within each N (removes the data-size effect), then "
              "averaged over N with ≥1 exploited seed. Features are measured *before* "
              "optimisation (π0's imagined occupancy / the data).", "",
              "| feature | ρ with d* | ρ with drop | ρ with peak true |", "|---|---|---|---|"]
    keepN = [N for N, g in s.groupby("N") if g.exploited.any()]
    res = []
    for f in feats:
        r = {}
        for t in ["dstar", "drop_frac", "R_peak"]:
            vals = [spearmanr(g[f], g[t]).correlation for N, g in s.groupby("N") if N in keepN]
            r[t] = np.nanmean(vals)
        res.append(dict(feature=f, **r))
        lines.append(f"| {f} | {r['dstar']:.2f} | {r['drop_frac']:.2f} | {r['R_peak']:.2f} |")
    lines += ["", f"N used: {', '.join(f'{int(n):,}' for n in keepN)}.", ""]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for j, N in enumerate(keepN):
        g = s[s.N == N]
        ax[0].scatter(g.delta_q0, g.drop_frac, s=12, color=SEQ[2 + j], label=f"N={N:,}")
        ax[1].scatter(g.disagree0, g.drop_frac, s=12, color=SEQ[2 + j], label=f"N={N:,}")
    ax[0].set_xlabel("δ (90th-pct TV, π0 imagined occupancy)")
    ax[1].set_xlabel("ensemble disagreement (π0 imagined occupancy)")
    for a in ax:
        a.set_xscale("log"); a.set_ylabel("relative drop"); a.legend(fontsize=6.5)
    fig.suptitle("Per-seed: pre-optimisation error vs exploitation", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "next_perseed.png"); plt.close(fig)
    return pd.DataFrame(res)


def main():
    lines = ["# FrozenLake follow-ups", ""]
    if list(RES.glob("horizon.csv")):
        horizon(lines)
    mopo(lines)
    bon(lines)
    mechanisms(lines)
    per_seed_regression(lines)
    (OUT / "next_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
