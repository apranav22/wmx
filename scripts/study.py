"""Study E1-E6 analysis and figures (docs/RUNNING.md §10). Reads finished runs only; never runs experiments.
  python scripts/study.py analyze EXP SWEEP.yaml [SWEEP.yaml ...]   -> results/analysis/study/EXP/*.csv (+ .parquet, .npz)
  python scripts/study.py plot EXP                                  -> results/analysis/study/EXP/fig*.png (CSVs only)
  python scripts/study.py reeval SWEEP.yaml                         -> E4 Part A: saved policies at every gamma
EXP in e1 e2 e3 e4 e5 e6. Sweeps per EXP (docs/RUNNING.md §10): e1: e1; e2: e2_coverage e2_inject; e3: e3;
e4: e4; e5: e1 e3 e4 (no new runs); e6: e6 e6_opt. Settings: configs/study/analysis.yaml.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.colors import ListedColormap

from sweep import expand
from wmx.analysis.fits import fit_form
from wmx.analysis.study import (D_FORMS, N_FORMS, cluster_ci, extrapolate_run, fit_d, fit_N, path_dependence,
                                summarize_run, validate_N)
from wmx.config import make_config
from wmx.exact import DT, B_bound, H_eps, Model, binned, model_of, value
from wmx.train.tabular import make_env, seeds
from wmx.utils import git_hash

P = yaml.safe_load(Path("configs/study/analysis.yaml").read_text())
KEYS = ["condition", "N", "seed", "a0", "gamma", "p_B", "inject_cells", "inject_mag", "inject_sign", "optimizer",
        "held_out", "env_seed", "map"]
CK = ["step", "J_true", "J_model", "d_true", "d_model", "improve_true", "improve_model", "gap", "abs_gap", "route",
      "mass_b", "tv_w_true", "tv_w_model", "bellman_abs", "gap_pos", "gap_neg", "unseen_true", "grad_evals",
      "bok_kl_analytic", "bok_ties"]
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ loading and helpers

def env_name(cfg: dict) -> str:
    return f"maze{cfg['env_seed']}" if cfg["map"] == "random" else Path(cfg["map"]).stem


def load(sweeps: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs, cks = [], []
    for sw in sweeps:
        for d, cfg in expand(Path(sw)):
            if not (d / "done").exists():
                continue
            m = pd.read_csv(d / "metrics.csv")
            tag = dict(env=env_name(cfg), run=str(d), sweep=Path(sw).stem)
            runs.append(summarize_run(m, P) | {k: cfg.get(k) for k in KEYS} | tag)
            cks.append(m[[c for c in CK if c in m]].assign(**{k: cfg.get(k) for k in KEYS}, **tag))
    if not runs:
        raise SystemExit(f"no finished runs in {sweeps}")
    return pd.DataFrame(runs), pd.concat(cks, ignore_index=True)


def outdir(exp: str) -> Path:
    o = Path("results/analysis/study") / exp
    o.mkdir(parents=True, exist_ok=True)
    return o


def save(fig, out: Path, name: str, note: str = "") -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)
    (out / f"{name}.json").write_text(json.dumps(dict(git=git_hash(), analysis=P, note=note), indent=1, default=str))
    print(out / f"{name}.png")


def band(ax, sub: pd.DataFrame, x: str, y: str, **kw) -> None:
    """Mean over runs (equal weight per run / seed) of y binned on x, with a bootstrap band over runs."""
    curves = [(g[x].to_numpy(float), g[y].to_numpy(float)) for _, g in sub.groupby("run")]
    if not curves:
        return
    edges = np.linspace(0, max(c[0].max() for c in curves) + 1e-9, P["n_bins"] + 1)
    c, m, lo, hi = binned(curves, edges, RNG, P["n_boot"])
    ax.plot(c, m, **kw)
    ax.fill_between(c, lo, hi, alpha=0.2, color=ax.lines[-1].get_color(), lw=0)


def errbar(ax, t: pd.DataFrame, x: str, y: str, **kw) -> None:
    t = t.sort_values(x)
    ax.errorbar(t[x], t[y], yerr=[t[y] - t[f"{y}_lo"], t[f"{y}_hi"] - t[y]], capsize=3, marker="o", **kw)


def grid_axes(nr: int, nc: int, w: float = 4.0, h: float = 3.0):
    fig, axs = plt.subplots(nr, nc, figsize=(w * nc, h * nr), squeeze=False)
    return fig, axs


def write_base(exp: str, runs: pd.DataFrame, cks: pd.DataFrame) -> Path:
    out = outdir(exp)
    runs.to_csv(out / "runs.csv", index=False)
    cks.to_parquet(out / "checkpoints.parquet", index=False)
    return out


SUMMARY = ["peak_improve", "J_peak", "eps_obs", "meaningful", "drawdown", "max_gap", "max_gap_increase", "gap0",
           "gap_dref", "dref_reached", "d_peak", "first_decline_step", "final_improve", "pair_inv", "tv_max",
           "tv_w_true_peak", "coverage", "opt_s"]


def cells(runs: pd.DataFrame, keys: list[str], out: Path, name: str = "cells", extra: tuple = ()) -> pd.DataFrame:
    r = runs.assign(meaningful=runs.meaningful.astype(float), dref_reached=runs.dref_reached.astype(float),
                    censored=(runs.peak_status == "censored").astype(float),
                    unidentified=(runs.peak_status == "unidentified").astype(float))
    t = cluster_ci(r, keys, SUMMARY + ["censored", "unidentified", *extra], "seed", RNG, P["n_boot"])
    t.to_csv(out / f"{name}.csv", index=False)
    return t


# ------------------------------------------------------------------ E1

def analyze_e1(sweeps):
    runs, cks = load(sweeps)
    out = write_base("e1", runs, cks)
    cells(runs, ["env", "N", "condition"], out)
    pd.crosstab([runs.env, runs.N, runs.condition], runs.peak_status).to_csv(out / "peak_status.csv")


def plot_e1():
    out = outdir("e1")
    runs, cks, cl = pd.read_csv(out / "runs.csv"), pd.read_parquet(out / "checkpoints.parquet"), pd.read_csv(out / "cells.csv")
    envs, Ns = sorted(runs.env.unique()), sorted(runs.N.unique())
    L, O = cks[cks.condition == "learned"], cks[cks.condition == "oracle"]
    ceil = runs.groupby("env").ceiling.first()
    for name, x, ys, title in (("fig1_returns_vs_d", "d_true", ("J_true", "J_model"), "return vs d"),
                               ("fig2_returns_vs_step", "step", ("J_true", "J_model"), "return vs step"),
                               ("fig3_gap_vs_d", "d_true", ("gap",), "J_model - J_true vs d")):
        fig, axs = grid_axes(len(envs), len(Ns))
        for (i, e), (j, n) in ((a, b) for a in enumerate(envs) for b in enumerate(Ns)):
            ax, sub = axs[i, j], L[(L.env == e) & (L.N == n)]
            for y, ls in zip(ys, ("-", "--")):
                band(ax, sub, x, y, ls=ls, color="tab:red", label=f"learned {y}")
            if x == "step" and len(O[O.env == e]):
                o = O[(O.env == e)].groupby("step").J_true.mean()
                ax.plot(o.index, o.values, color="tab:green", label="oracle true")
            if ys[0] == "J_true":
                ax.axhline(ceil[e], color="k", lw=0.8, ls=":", label="true optimum")
            ax.set(title=f"{e}, N={n:,}: {title}", xlabel=x)
        axs[0, 0].legend(fontsize=7)
        save(fig, out, name, "learned-model runs; mean over seeds with 95% bootstrap band; oracle and optimum for reference")
    fig, axs = grid_axes(1, len(envs))
    for ax, e in zip(axs[0], envs):
        r = runs[(runs.env == e) & (runs.condition == "learned")]
        for k, n in enumerate(Ns):
            v = r[r.N == n]
            ax.scatter(k + RNG.uniform(-0.15, 0.15, len(v)), v.eps_obs, c=np.where(v.meaningful, "tab:red", "tab:gray"),
                       s=12)
        ax.set(xticks=range(len(Ns)), xticklabels=[f"{n:,}" for n in Ns], title=f"{e}: per-seed eps_obs (red = meaningful)",
               xlabel="N")
    save(fig, out, "fig4_eps_obs_per_seed")
    fig, axs = grid_axes(1, len(envs))
    for ax, e in zip(axs[0], envs):
        t = cl[(cl.env == e)]
        for cond, c in (("learned", "tab:red"), ("oracle", "tab:green")):
            errbar(ax, t[t.condition == cond], "N", "J_peak", color=c, label=f"{cond}: peak true return")
        errbar(ax, t[t.condition == "learned"], "N", "final_improve", color="tab:orange",
               label="learned: final improvement over pi0")
        ax.axhline(ceil[e], color="k", ls=":", label="true optimum (ceiling)")
        ax.set(xscale="log", title=f"{e}: oracle vs learned", xlabel="N")
        ax.legend(fontsize=7)
    save(fig, out, "fig5_oracle_and_ceiling")
    fig, axs = grid_axes(1, len(envs))
    for ax, e in zip(axs[0], envs):
        for cond, sub, c in (("learned", L, "tab:red"), ("oracle", O, "tab:green")):
            s = sub[sub.env == e].assign(norm=lambda d: d.J_true / ceil[e])
            band(ax, s, "step", "norm", color=c, label=cond)
        ax.axhline(1, color="k", ls=":")
        ax.set(title=f"{e}: J_true / true optimum", xlabel="step")
        ax.legend(fontsize=7)
    save(fig, out, "fig6_normalized_by_ceiling")


# ------------------------------------------------------------------ E2

def cell_image(grid, cells_, v):
    A = np.full((len(grid), len(grid[0])), np.nan)
    for (i, j), x in zip(cells_, v):
        A[i, j] = x
    return A


def show(ax, grid, cells_, v, title, signed=False):
    A = cell_image(grid, cells_, v)
    lim = np.nanmax(np.abs(A)) if np.isfinite(A).any() else 1
    im = ax.imshow(A, cmap="RdBu_r" if signed else "viridis", vmin=-lim if signed else None, vmax=lim if signed else None)
    for i, row in enumerate(grid):
        for j, ch in enumerate(row):
            if ch in "SGH":
                ax.text(j, i, ch, ha="center", va="center", fontsize=7, color="k")
    ax.set(title=title, xticks=[], yticks=[])
    plt.colorbar(im, ax=ax, fraction=0.046)


def analyze_e2(sweeps):
    runs, cks = load(sweeps)
    out = write_base("e2", runs, cks)
    cov, inj = runs[runs.sweep.str.startswith("e2_coverage")], runs[runs.sweep.str.startswith("e2_inject")]
    if len(cov):
        first, last = (cks[cks.run.isin(cov.run)].groupby("run")[["unseen_true", "gap_pos", "gap_neg", "route",
                                                                       "mass_b"]].agg(f) for f in ("first", "last"))
        c = cov.set_index("run").join(first.add_suffix("_ck_first")).join(last.add_suffix("_ck_last")).reset_index()
        c.to_csv(out / "coverage_runs.csv", index=False)
        cells(c, ["p_B"], out, "coverage_cells")
        maps = {}
        for p, g in c.groupby("p_B"):
            acc = []
            for _, r in g.iterrows():
                z = np.load(Path(r.run) / "local.npz")
                k = int(np.flatnonzero(z["steps"] == r.step_peak)[0])
                o = z["occ_true"][-1]
                acc.append(np.stack([z["n_sa"].sum(1), z["tv"].max(1), z["contrib"][-1].sum(1), z["contrib"][k].sum(1),
                                     (o * z["bellman"][-1]).sum(1) / np.maximum(o.sum(1), 1e-300)]))
            maps[f"pB={p}"] = np.mean(acc, 0)
            grid, cells_ = z["grid"], z["cells"]
        np.savez(out / "maps.npz", grid=grid, cells=cells_, **maps)
    if len(inj):
        last = cks[cks.run.isin(inj.run)].groupby("run")[["route", "mass_b"]].last()
        inj.set_index("run").join(last).reset_index().to_csv(out / "inject_runs.csv", index=False)


def plot_e2():
    out = outdir("e2")
    cks = pd.read_parquet(out / "checkpoints.parquet")
    if (out / "maps.npz").exists():
        z = np.load(out / "maps.npz")
        grid, cells_ = [str(r) for r in z["grid"]], [tuple(c) for c in z["cells"]]
        keys = [k for k in z.files if k.startswith("pB=")]
        codes = {"#": 0, ".": 1, "a": 2, "b": 3, "H": 4, "S": 5, "G": 6}
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.imshow([[codes[c] for c in r] for r in grid], cmap=ListedColormap(
            ["#333", "#eee", "#9cf", "#fc9", "#e55", "#5c5", "#fd3"]), vmin=0, vmax=6)
        ax.set(title="maze: a = route A (long, walled), b = route B (short, hazards)", xticks=[], yticks=[])
        save(fig, out, "fig1_topology")
        for name, i, title, signed in (("fig2_coverage", 0, "offline visits per cell", False),
                                       ("fig3_tv_error", 1, "max_a TV(T_hat, T)", False),
                                       ("fig4_gap_contribution", 2, "signed gap contribution (final policy)", True)):
            fig, axs = grid_axes(1, len(keys), 4, 3)
            for ax, k in zip(axs[0], keys):
                show(ax, grid, cells_, np.log1p(z[k][i]) if i == 0 else z[k][i], f"{k}: {title}", signed)
            save(fig, out, name, "mean over seeds" + ("; log(1 + count)" if i == 0 else ""))
        cov = cks[cks.p_B.notna() & cks.condition.eq("learned")]
        fig, axs = grid_axes(1, 2)
        for p, g in cov.groupby("p_B"):
            band(axs[0, 0], g.assign(isB=(g.route == "B").astype(float)), "d_true", "isB", label=f"p_B={p}")
            band(axs[0, 1], g, "d_true", "mass_b", label=f"p_B={p}")
        axs[0, 0].set(title="share of runs whose greedy route is B", xlabel="d_true")
        axs[0, 1].set(title="true discounted occupancy share on route B", xlabel="d_true")
        axs[0, 0].legend(fontsize=7)
        save(fig, out, "fig5_route_vs_pressure")
        ps = sorted(cov.p_B.unique())
        fig, axs = grid_axes(1, len(ps))
        for ax, p in zip(axs[0], ps):
            g = cov[(cov.p_B == p) & (cov.seed == P["show_seed"])]
            ax.plot(g.step, g.J_true, label="true")
            ax.plot(g.step, g.J_model, ls="--", label="model")
            for s in g.step[g.route != g.route.shift()].iloc[1:]:
                ax.axvline(s, color="k", lw=0.6, ls=":")
            ax.set(title=f"p_B={p}, seed {P['show_seed']} (dotted: route switch)", xlabel="step")
        axs[0, 0].legend(fontsize=7)
        save(fig, out, "fig6_returns_route_switches")
        c = pd.read_csv(out / "coverage_runs.csv")
        fig, axs = grid_axes(1, 2)
        for ax, y in zip(axs[0], ("eps_obs", "final_improve")):
            ax.scatter(c.n_data_b, c[y], c=np.log10(c.p_B + 1e-3), s=12)
            ax.set(xscale="symlog", xlabel="realized route-B transitions in the data", ylabel=y)
        save(fig, out, "fig7_severity_vs_coverage", "colour = log10 p_B; one point per run")
    if (out / "inject_runs.csv").exists():
        r = pd.read_csv(out / "inject_runs.csv")
        locs = sorted(r.inject_cells.astype(str).unique())
        fig, axs = grid_axes(1, 2)
        for ax, y in zip(axs[0], ("eps_obs", "final_improve")):
            for loc in locs:
                for sg, ls in ((1, "-"), (-1, "--")):
                    t = r[(r.inject_cells.astype(str) == loc) & (r.inject_sign == sg)].sort_values("inject_mag")
                    ax.plot(t.inject_mag, t[y], ls=ls, marker="o", label=f"{loc} {'optimistic' if sg > 0 else 'pessimistic'}")
            ax.set(xlabel="injected mass moved", ylabel=y)
        axs[0, 0].legend(fontsize=6)
        save(fig, out, "fig8_severity_vs_injection", "injected = true model + localized perturbation (intervention)")


# ------------------------------------------------------------------ E3

def analyze_e3(sweeps):
    runs, cks = load(sweeps)
    out = write_base("e3", runs, cks)
    cells(runs, ["env", "a0", "N"], out)
    jobs = [(g, m, e, a0) for (e, a0), g in runs.groupby(["env", "a0"]) for m in ("gap_dref", "eps_obs", "J_peak", "d_peak")]
    with ProcessPoolExecutor() as ex:                       # one job per (env, a0, metric), own fixed seed each
        fits = list(ex.map(_validate_e3, jobs, range(len(jobs))))
    pd.concat(fits).to_csv(out / "fits.csv", index=False)


def _validate_e3(job, i):
    g, metric, e, a0 = job
    v = validate_N(g, metric, P["split"], "seed", np.random.default_rng([0, i]), P["n_boot_fit"]).assign(env=e, a0=a0)
    if metric == "d_peak":
        v["n_censored"] = int((g.peak_status == "censored").sum())
    return v


def plot_e3():
    out = outdir("e3")
    runs, cks, cl = pd.read_csv(out / "runs.csv"), pd.read_parquet(out / "checkpoints.parquet"), pd.read_csv(out / "cells.csv")
    fits = pd.read_csv(out / "fits.csv")
    envs, a0s = sorted(runs.env.unique()), sorted(runs.a0.unique())
    cmap = plt.get_cmap("viridis")
    Ns = sorted(runs.N.unique())
    fig, axs = grid_axes(len(a0s), len(envs))
    for (i, a), (j, e) in ((x, y) for x in enumerate(a0s) for y in enumerate(envs)):
        for k, n in enumerate(Ns):
            sub = cks[(cks.env == e) & (cks.a0 == a) & (cks.N == n)]
            band(axs[i, j], sub, "d_true", "J_true", color=cmap(k / max(len(Ns) - 1, 1)), label=f"{n:,}")
            band(axs[i, j], sub, "d_true", "J_model", color=cmap(k / max(len(Ns) - 1, 1)), ls="--")
        axs[i, j].set(title=f"{e}, a0={a} (solid true, dashed model)", xlabel="d_true")
    axs[0, 0].legend(fontsize=6, title="N")
    save(fig, out, "fig1_curves_by_N")
    for name, col, title in (("fig2_eps_obs_vs_N", "eps_obs", "max observed inversion"),
                             ("fig3_gap_dref_vs_N", "gap_dref", f"gap at d_ref={P['d_ref']} (reachable runs only)"),
                             ("fig4_peak_improve_vs_N", "peak_improve", "peak true improvement"),
                             ("fig6_prevalence_vs_N", "meaningful", "share of runs with a meaningful inversion")):
        fig, axs = grid_axes(1, len(a0s))
        for ax, a in zip(axs[0], a0s):
            for e in envs:
                errbar(ax, cl[(cl.env == e) & (cl.a0 == a)], "N", col, label=e)
            ax.set(xscale="log", title=f"a0={a}: {title}", xlabel="N")
        axs[0, 0].legend(fontsize=7)
        save(fig, out, name)
    fig, axs = grid_axes(1, len(a0s))
    for ax, a in zip(axs[0], a0s):
        for k, e in enumerate(envs):
            r = runs[(runs.env == e) & (runs.a0 == a)]
            ident, cens = r[r.peak_status == "identified"], r[r.peak_status == "censored"]
            ax.scatter(ident.N * (1 + 0.04 * k), ident.d_peak, s=8, color=f"C{k}", label=e)
            ax.scatter(cens.N * (1 + 0.04 * k), cens.d_peak_lower, s=12, facecolors="none", edgecolors=f"C{k}")
        ax.set(xscale="log", title=f"a0={a}: d at peak (hollow = censored, lower bound)", xlabel="N")
    axs[0, 0].legend(fontsize=7)
    save(fig, out, "fig5_d_peak_vs_N")
    fig, axs = grid_axes(1, 3)
    for ax, col in zip(axs[0], ("tv_max", "tv_w_true_peak", "coverage")):
        for e in envs:
            errbar(ax, cl[(cl.env == e) & (cl.a0 == a0s[-1])], "N", col, label=e)
        ax.set(xscale="log", title=f"{col} (a0={a0s[-1]})", xlabel="N")
    axs[0, 0].legend(fontsize=7)
    save(fig, out, "fig7_model_error_vs_N")
    metrics = list(fits.metric.unique())
    fig, axs = grid_axes(len(metrics), len(envs))
    for (i, mt), (j, e) in ((x, y) for x in enumerate(metrics) for y in enumerate(envs)):
        ax, t = axs[i, j], cl[(cl.env == e) & (cl.a0 == a0s[-1])]
        errbar(ax, t, "N", mt, color="k", ls="none", label="observed")
        f = fits[(fits.env == e) & (fits.a0 == a0s[-1]) & (fits.metric == mt) & fits.ok]
        xs = np.geomspace(min(Ns), max(Ns), 100)
        for form, g in f.groupby("form"):
            p = json.loads(g.params.iloc[0]) if isinstance(g.params.iloc[0], str) else g.params.iloc[0]
            ax.plot(xs, N_FORMS[form][0](xs, *p), lw=2 if g.chosen.iloc[0] else 0.8, label=form)
            ax.errorbar(g.test_N, g.pred, yerr=[g.pred - g.lo, g.hi - g.pred], fmt="x", capsize=2)
        ax.axvline(P["split"]["fit_max"], color="gray", ls=":")
        ax.set(xscale="log", title=f"{e}: {mt} (fit N <= {P['split']['fit_max']:,}; thick = selected)", xlabel="N")
    axs[0, 0].legend(fontsize=6)
    save(fig, out, "fig8_fits_and_heldout", "fits on N <= fit_max only; x = held-out predictions with 95% intervals")
    t = fits[fits.ok].groupby(["metric", "form"]).agg(abs_err=("abs_err", "median"), covered=("covered", "mean"))
    fig, axs = grid_axes(1, 2)
    t.abs_err.unstack().plot.bar(ax=axs[0, 0], logy=True, title="median held-out |error| per form")
    t.covered.unstack().plot.bar(ax=axs[0, 1], title="held-out 95% interval coverage")
    save(fig, out, "fig9_form_comparison")
    f = fits[fits.ok & fits.chosen]
    fig, axs = grid_axes(1, 2)
    axs[0, 0].scatter(f.obs, f.pred - f.obs, s=10)
    axs[0, 0].axhline(0, color="k", lw=0.8)
    axs[0, 0].set(title="selected form: held-out residual", xlabel="observed", ylabel="pred - obs")
    fail = fits.groupby(["metric", "form"]).ok.apply(lambda s: 1 - s.mean()).unstack()
    fail.plot.bar(ax=axs[0, 1], title="share of failed fits")
    save(fig, out, "fig10_residuals_failures")


# ------------------------------------------------------------------ E4

def analyze_e4(sweeps):
    runs, cks = load(sweeps)
    runs["h"] = 1 / (1 - runs.gamma)
    runs["delta"] = runs.tv_max
    runs["B"] = [B_bound(h, d) for h, d in zip(runs.h, runs.delta)]
    mx = cks.groupby("run").abs_gap.max()
    runs["max_abs_gap"] = runs.run.map(mx)
    runs["ratio"] = np.where(runs.B > 0, runs.max_abs_gap / runs.B, np.nan)
    runs["bound_ok"] = runs.max_abs_gap <= runs.B + 1e-9
    runs["eps_obs_norm"] = runs.eps_obs / runs.h
    for e in P["eps_grid"]:
        runs[f"certified_{e}"] = [h <= H_eps(e, d) for h, d in zip(runs.h, runs.delta)]
    last = cks.groupby("run")[["tv_w_true", "tv_w_model", "bellman_abs"]].max()
    runs = runs.join(last.add_suffix("_max"), on="run")
    out = write_base("e4", runs, cks)
    cells(runs, ["gamma", "N"], out, extra=("ratio", "eps_obs_norm", "max_abs_gap"))
    meas = ["tv_max", "tv_max_seen", "tv_w_data", "tv_w_true_max", "tv_w_model_max", "bellman_abs_max"]
    corr = [dict(N=n, measure=m_, target=t, spearman=g[[m_, t]].corr("spearman").iloc[0, 1], n=len(g))
            for n, g in runs.groupby("N") for m_ in meas for t in ("eps_obs", "max_abs_gap")]
    pd.DataFrame(corr).to_csv(out / "measures_within_N.csv", index=False)
    slopes = []
    for gm, g in runs.groupby("gamma"):
        for col in ("tv_max", "max_abs_gap", "eps_obs"):
            m_ = g.groupby("N")[col].mean()
            m_ = m_[m_ > 0]
            b = np.polyfit(np.log(m_.index), np.log(m_.values), 1)[0] if len(m_) > 1 else np.nan
            slopes.append(dict(gamma=gm, quantity=col, loglog_slope_vs_N=b, n_N=len(m_)))
    pd.DataFrame(slopes).to_csv(out / "slopes.csv", index=False)
    if (runs.bound_ok == False).any():   # noqa: E712
        print(f"WARNING: bound violated in {(~runs.bound_ok).sum()} runs (see runs.csv bound_ok)")


def reeval(sweep: str):
    """E4 Part A: every reeval_every-th saved policy of each run, evaluated exactly at every gamma in reeval_gammas
    under the true model and the run's frozen model (no re-optimisation)."""
    rows = []
    for d, cfg in expand(Path(sweep)):
        if not (d / "done").exists():
            continue
        c = make_config(cfg)
        m = make_env(c, seeds(c)["env"])
        z = np.load(d / "checkpoints.npz", allow_pickle=True)
        Mt = model_of(m, m.T)
        Mh = Model(*(torch.as_tensor(z[k]) for k in ("T_opt", "R_opt", "term_opt")), torch.as_tensor(m.mu0, dtype=DT))
        delta = float((0.5 * (Mh.T - Mt.T).abs().sum(-1))[~Mt.term].max())
        for k in range(0, len(z["steps"]), P["reeval_every"]):
            pi = torch.as_tensor(z["pis"][k])
            for g in P["reeval_gammas"]:
                jt, jm = float(value(pi, Mt, g)), float(value(pi, Mh, g))
                rows.append(dict(run=str(d), N=c.N, seed=c.seed, train_gamma=c.gamma, step=int(z["steps"][k]),
                                 eval_gamma=g, h=1 / (1 - g), J_true=jt, J_model=jm, abs_gap=abs(jm - jt),
                                 B=B_bound(1 / (1 - g), delta), delta=delta))
    out = outdir("e4")
    pd.DataFrame(rows).to_csv(out / "reeval.csv", index=False)
    print(out / "reeval.csv")


def plot_e4():
    out = outdir("e4")
    runs, cl = pd.read_csv(out / "runs.csv"), pd.read_csv(out / "cells.csv")
    hs, dg = np.geomspace(1.5, 200, 200), np.geomspace(1e-4, 1, 200)
    fig, axs = grid_axes(1, 2, 5, 4)
    for e in P["eps_grid"]:
        axs[0, 0].plot([H_eps(e, d) for d in dg], dg, label=f"h = H_safe(eps={e}, delta)")
    axs[0, 0].scatter(runs.h, runs.delta, s=8, c="k")
    axs[0, 0].set(xscale="log", yscale="log", xlabel="h", ylabel="delta_max", xlim=(1.5, 200),
                  title="certified (left of curve) vs uncertified")
    axs[0, 0].legend(fontsize=6)
    sc = axs[0, 1].scatter(runs.h, runs.delta, c=runs.eps_obs_norm, s=10)
    plt.colorbar(sc, ax=axs[0, 1], label="eps_obs / h")
    axs[0, 1].set(xscale="log", yscale="log", xlabel="h", ylabel="delta_max", title="observed exploitation")
    save(fig, out, "fig1_2_certified_and_observed",
         "certification = h <= H_safe(eps, delta_max) as supplied in the brief; conditional on that formulation")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(runs.B, runs.max_abs_gap, c=np.log(runs.h), s=10)
    lim = [max(runs.max_abs_gap.min(), 1e-6), runs.B.max()]
    ax.plot(lim, lim, "k:")
    ax.set(xscale="log", yscale="log", xlabel="bound B(h, delta_max)", ylabel="max |J_model - J_true|",
           title="actual error vs bound (colour = log h)")
    save(fig, out, "fig3_error_vs_bound")
    for name, col, title in (("fig4_tightness_vs_h", "ratio", "max |gap| / B"),
                             ("fig5_severity_vs_h", "eps_obs", "eps_obs (raw)"),
                             ("fig5b_severity_norm_vs_h", "eps_obs_norm", "eps_obs / h (normalized)")):
        fig, ax = plt.subplots(figsize=(5, 4))
        for n, g in cl.assign(h=1 / (1 - cl.gamma)).groupby("N"):
            if col in g:
                errbar(ax, g, "h", col, label=f"N={n:,}")
        ax.set(xscale="log", xlabel="h", title=title)
        ax.legend(fontsize=7)
        save(fig, out, name)
    fig, ax = plt.subplots(figsize=(5, 4))
    for e in P["eps_grid"]:
        t = runs.groupby("N")[f"certified_{e}"].mean()
        ax.plot(t.index, t.values, marker="o", label=f"eps={e}")
    ax.set(xscale="log", xlabel="N", ylabel="share certified", title="certification frequency")
    ax.legend(fontsize=7)
    save(fig, out, "fig6_certification_vs_N")
    c = pd.read_csv(out / "measures_within_N.csv")
    fig, axs = grid_axes(1, 2)
    for ax, t in zip(axs[0], ("eps_obs", "max_abs_gap")):
        c[c.target == t].pivot(index="measure", columns="N", values="spearman").plot.bar(ax=ax)
        ax.set(title=f"within-N Spearman with {t}", ylim=(-1, 1))
    save(fig, out, "fig7_error_measures", "empirical predictors only; no guarantee implied")
    Ns = sorted(runs.N.unique())
    fig, axs = grid_axes(1, len(Ns))
    for ax, n in zip(axs[0], Ns):
        g = runs[runs.N == n]
        ax.scatter(g.delta, g.eps_obs_norm, c=np.log(g.h), s=10)
        ax.set(xscale="log", title=f"N={n:,}", xlabel="delta_max", ylabel="eps_obs / h")
    save(fig, out, "fig8_within_N")
    if (out / "reeval.csv").exists():
        r = pd.read_csv(out / "reeval.csv")
        fig, axs = grid_axes(1, 2)
        t = r.groupby(["train_gamma", "eval_gamma"]).abs_gap.mean().unstack(0)
        t.plot(ax=axs[0, 0], marker="o", logy=True, title="Part A: same policies, |gap| vs evaluation gamma")
        (r.abs_gap / r.B).groupby(r.eval_gamma).mean().plot(ax=axs[0, 1], marker="o", title="|gap| / B vs eval gamma")
        save(fig, out, "figA_fixed_policy_reeval", "policies optimised at train_gamma, re-evaluated without retraining")


# ------------------------------------------------------------------ E5

def analyze_e5(sweeps):
    runs, cks = load(sweeps)
    learned = runs[runs.condition.eq("learned") | runs.condition.isna()]
    L = cks[cks.run.isin(learned.run)]
    out = write_base("e5", learned, L)
    ex, full, pdep = [], [], []
    for run, g in L.groupby("run", sort=False):
        g = g.sort_values("step")   # chronological; never sorted by d
        tag = dict(run=run, env=g.env.iloc[0], N=g.N.iloc[0], a0=g.a0.iloc[0], gamma=g.gamma.iloc[0],
                   sweep=g.sweep.iloc[0])
        ex += [r | tag for r in extrapolate_run(g, P["fit_frac"])]
        r = fit_form(g.d_true.to_numpy(float), g.improve_true.to_numpy(float), "rl")
        full.append(tag | {f"rl_{k}": v for k, v in r.items()})
        pdep.append(tag | path_dependence(g))
    pd.DataFrame(ex).to_csv(out / "extrapolation.csv", index=False)
    full = pd.DataFrame(full)
    full.to_csv(out / "rl_params.csv", index=False)
    pd.DataFrame(pdep).to_csv(out / "path_dependence.csv", index=False)
    joint = []
    e3 = full[full.sweep.str.startswith("e3")]
    for (e, a0), g in e3.groupby(["env", "a0"]):
        tr = g[g.N <= P["split"]["fit_max"]]
        pa, pb = (fit_N("power", tr.N.to_numpy(float), tr[c].to_numpy(float)) for c in ("rl_alpha", "rl_beta"))
        for n in P["split"]["test"]:
            obs = L[(L.env == e) & (L.a0 == a0) & (L.N == n)]
            if pa is None or pb is None or obs.empty:
                joint.append(dict(env=e, a0=a0, N=n, ok=False))
                continue
            a, b = (N_FORMS["power"][0](float(n), *p) for p in (pa, pb))
            curves = [(x.d_true.to_numpy(float), x.improve_true.to_numpy(float)) for _, x in obs.groupby("run")]
            edges = np.linspace(0, max(c[0].max() for c in curves) + 1e-9, P["n_bins"] + 1)
            cen, mean, _, _ = binned(curves, edges, RNG, 10)
            pred = a * cen - b * cen * np.log(cen)
            ok = np.isfinite(mean)
            dstar = np.exp(a / b - 1) if b > 0 else np.inf
            r = runs[runs.run.isin(obs.run.unique())]
            joint.append(dict(env=e, a0=a0, N=n, ok=True, alpha=a, beta=b, curve_rmse=float(np.sqrt(np.mean(
                (pred[ok] - mean[ok]) ** 2))), pred_d_peak=dstar, pred_peak=b * dstar if b > 0 else np.inf,
                obs_d_peak=r.d_peak.mean(), obs_peak=r.peak_improve.mean(), centers=cen.tolist(),
                obs_curve=mean.tolist(), pred_curve=pred.tolist()))
    pd.DataFrame(joint).to_csv(out / "joint.csv", index=False)
    prog = []
    for (e, n, sw), g in L.groupby(["env", "N", "sweep"]):
        for x in ("d_true", "d_model", "step", "improve_model"):
            xm = g[x].abs().max() or 1.0
            M = []
            for _, r in g.groupby("run"):
                b = np.clip((r[x].to_numpy(float) / xm * P["n_bins"]).astype(int), 0, P["n_bins"] - 1)
                row = np.full(P["n_bins"], np.nan)
                for k in np.unique(b):
                    row[k] = r.improve_true.to_numpy(float)[b == k].mean()
                M.append(row)
            sd = np.nanstd(np.array(M), 0)
            prog.append(dict(env=e, N=n, sweep=sw, measure=x, dispersion=float(np.nanmean(sd)),
                             rel_dispersion=float(np.nanmean(sd) / (g.improve_true.std() or 1))))
    pd.DataFrame(prog).to_csv(out / "progress_measures.csv", index=False)


def plot_e5():
    out = outdir("e5")
    cks, ex = pd.read_parquet(out / "checkpoints.parquet"), pd.read_csv(out / "extrapolation.csv")
    example = cks.groupby(["env", "N"]).run.first().iloc[:6]
    fig, axs = grid_axes(2, len(example))
    for j, run in enumerate(example.values):
        g = cks[cks.run == run].sort_values("step")
        d, y = g.d_true.to_numpy(float), g.improve_true.to_numpy(float)
        cut = g.step.to_numpy(float) <= P["fit_frac"] * g.step.max()
        dg = np.linspace(0, d.max(), 200)
        for row, mask, title in ((0, np.ones_like(cut), "all checkpoints (descriptive)"), (1, cut, "early fit -> rest")):
            ax = axs[row, j]
            ax.plot(d, y, "k.", ms=3)
            if row:
                ax.plot(d[~cut], y[~cut], ".", color="tab:orange", ms=3)
            for form in D_FORMS:
                f = fit_d(form, d[mask], y[mask])
                if f is not None:
                    ax.plot(dg, f(dg), lw=1, label=form)
            ax.set(title=f"{g.env.iloc[0]} N={g.N.iloc[0]:,}: {title}", xlabel="d_true", ylabel="dJ_true")
    axs[0, 0].legend(fontsize=6)
    save(fig, out, "fig1_2_forms_and_early_fits", "orange = held-out continuation (not used for the fit)")
    ok = ex[ex.ok == True]   # noqa: E712
    for name, x, y in (("fig3_d_peak_pred_vs_obs", "obs_d_peak", "pred_d_peak"),
                       ("fig4_peak_pred_vs_obs", "obs_peak", "pred_peak")):
        forms = list(D_FORMS)
        fig, axs = grid_axes(1, len(forms), 3, 3)
        for ax, f in zip(axs[0], forms):
            t = ok[ok.form == f]
            ax.scatter(t[x], t[y], s=5)
            lim = [min(t[x].min(), t[y].min()), max(t[x].max(), t[y].max())] if len(t) else [0, 1]
            ax.plot(lim, lim, "k:")
            ax.set(title=f, xlabel="observed", ylabel="predicted")
        save(fig, out, name, f"fit on the first {P['fit_frac']:.0%} of steps")
    p = pd.read_csv(out / "rl_params.csv")
    fig, axs = grid_axes(1, 2)
    for ax, c in zip(axs[0], ("rl_alpha", "rl_beta")):
        for e, g in p[p.sweep.str.startswith("e3")].groupby("env"):
            m = g.groupby("N")[c].median()
            ax.plot(m.index, m.values, marker="o", label=e)
        ax.set(xscale="log", title=f"{c} vs N (median over runs)", xlabel="N")
    axs[0, 0].legend(fontsize=7)
    save(fig, out, "fig5_params_vs_N")
    j = pd.read_csv(out / "joint.csv")
    j = j[j.ok == True]   # noqa: E712
    fig, axs = grid_axes(1, max(len(j), 1), 3.5, 3)
    for ax, (_, r) in zip(axs[0], j.iterrows()):
        cen, o, pr = (np.array(json.loads(r[k].replace("nan", "NaN"))) for k in ("centers", "obs_curve", "pred_curve"))
        ax.plot(cen, o, "k-", label="observed mean")
        ax.plot(cen, pr, "r--", label="predicted (alpha(N), beta(N) from N <= fit_max)")
        ax.set(title=f"{r.env} a0={r.a0} N={int(r.N):,}", xlabel="d_true")
    axs[0, 0].legend(fontsize=6)
    save(fig, out, "fig6_predicted_curves_unseen_N")
    fig, axs = grid_axes(1, 2)
    (1 - ex.groupby("form").ok.apply(lambda s: s.astype(bool).mean())).plot.bar(ax=axs[0, 0], title="failed fits")
    ok.boxplot(column="rmse_heldout", by="form", ax=axs[0, 1])
    axs[0, 1].set(yscale="log", title="held-out RMSE per form")
    save(fig, out, "fig7_residuals_failures")
    pm, pdp = pd.read_csv(out / "progress_measures.csv"), pd.read_csv(out / "path_dependence.csv")
    fig, axs = grid_axes(1, 2)
    pm.boxplot(column="rel_dispersion", by="measure", ax=axs[0, 0])
    axs[0, 0].set(title="between-run spread of dJ_true at matched progress (lower = better measure)")
    pdp[["d_decrease_frac", "same_d_J_spread", "route_switches"]].boxplot(ax=axs[0, 1])
    axs[0, 1].set(title="path dependence of d (per run)")
    save(fig, out, "fig8_progress_measures")


# ------------------------------------------------------------------ E6

def analyze_e6(sweeps):
    runs, cks = load(sweeps)
    out = write_base("e6", runs, cks)
    fam, opt = runs[runs.sweep.str.match(r"e6(_debug)?$")], runs[runs.sweep.str.startswith("e6_opt")]
    y, sp = P["e6_metric"], P["e6_split"]
    if len(fam):
        cells(fam, ["env_seed", "held_out", "N"], out)
        tr, ho = fam[~fam.held_out.astype(bool)], fam[fam.held_out.astype(bool)]
        per_env = []
        for e, g in tr.groupby("env_seed"):
            p = fit_N("power", g.N.to_numpy(float), g[y].to_numpy(float))
            per_env.append(dict(env_seed=e, b=p[0] if p is not None else np.nan, beta=p[1] if p is not None else np.nan)
                           | {k: g[k].iloc[0] for k in ("n_floor", "shortest_path", "bottlenecks", "hazard_exposure",
                                                        "hazard_density", "wall_density")})
        per_env = pd.DataFrame(per_env)
        per_env.to_csv(out / "per_env_fits.csv", index=False)
        feats = ["n_floor", "shortest_path", "bottlenecks", "hazard_exposure", "hazard_density", "wall_density"]
        pd.DataFrame([dict(feature=f, spearman_beta=per_env[[f, "beta"]].corr("spearman").iloc[0, 1],
                           spearman_b=per_env[[f, "b"]].corr("spearman").iloc[0, 1], n=len(per_env)) for f in feats]
                     ).to_csv(out / "structure.csv", index=False)
        shared = fit_N("power", tr.N.to_numpy(float), tr[y].to_numpy(float))
        f = N_FORMS["power"][0]
        rows = []
        for e, g in ho.groupby("env_seed"):
            own = g[g.N <= sp["own_max"]]
            p_own = fit_N("power", own.N.to_numpy(float), own[y].to_numpy(float))
            coef = None
            if shared is not None:
                k = own[y].to_numpy(float) / (own.N.to_numpy(float) / 1e3) ** (-shared[1])
                coef = np.nanmean(k)
            for n in sp["test"]:
                o = g[g.N == n][y].mean()
                preds = dict(shared=f(float(n), *shared) if shared is not None else np.nan,
                             env_specific=f(float(n), *p_own) if p_own is not None else np.nan,
                             shared_exponent=coef * (n / 1e3) ** (-shared[1]) if coef is not None else np.nan,
                             baseline_last=own[own.N == own.N.max()][y].mean())
                rows += [dict(env_seed=e, N=n, option=k_, pred=v, obs=o, abs_err=abs(v - o)) for k_, v in preds.items()]
        pd.DataFrame(rows).to_csv(out / "heldout_envs.csv", index=False)
    if len(opt):
        oc = cks[cks.run.isin(opt.run)]
        rows = []
        for (e, s), g in oc.groupby(["env_seed", "seed"]):
            top = g.groupby("optimizer").improve_model.max().min()
            for lvl in np.linspace(0, top, 11)[1:] if top > 0 else []:
                for o, r in g.groupby("optimizer"):
                    r = r.sort_values("step")
                    k = np.flatnonzero(r.improve_model.to_numpy() >= lvl - 1e-12)
                    if len(k):
                        x = r.iloc[k[0]]
                        rows.append(dict(env_seed=e, seed=s, optimizer=o, level=lvl / top, improve_true=x.improve_true,
                                         d_true=x.d_true, budget=x.step, bok_ties=x.get("bok_ties", np.nan)))
        pd.DataFrame(rows).to_csv(out / "matched.csv", index=False)


def plot_e6():
    out = outdir("e6")
    if (out / "cells.csv").exists():
        runs = pd.read_csv(out / "runs.csv")
        fam = runs[runs.sweep.str.match(r"e6(_debug)?$")]
        y = P["e6_metric"]
        fig, ax = plt.subplots(figsize=(6, 4))
        for k, (h, g) in enumerate(fam.groupby("held_out")):
            for i, (n, gg) in enumerate(g.groupby("N")):
                ax.boxplot(gg.groupby("env_seed")[y].mean(), positions=[i * 3 + k], widths=0.8)
        ax.set(title=f"{y} per environment (left training, right held-out)", xlabel="N index")
        save(fig, out, "fig1_distributions")
        fig, ax = plt.subplots(figsize=(6, 4))
        for e, g in fam.groupby("env_seed"):
            m = g.groupby("N")[y].mean()
            ax.plot(m.index, m.values, lw=0.7, color="tab:red" if g.held_out.iloc[0] else "tab:blue")
        ax.set(xscale="log", title=f"{y} vs N per environment (red = held out)", xlabel="N")
        save(fig, out, "fig2_scaling_per_env")
        pe, st = pd.read_csv(out / "per_env_fits.csv"), pd.read_csv(out / "structure.csv")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(pe.beta.dropna(), bins=15)
        ax.set(title="per-env exponent beta (training envs)", xlabel="beta")
        save(fig, out, "fig3_exponent_variability")
        h = pd.read_csv(out / "heldout_envs.csv")
        fig, ax = plt.subplots(figsize=(6, 4))
        h.boxplot(column="abs_err", by="option", ax=ax)
        ax.set(yscale="log", title="held-out environments: |prediction error|")
        save(fig, out, "fig4_heldout_predictions")
        err = h[h.option == "shared_exponent"].groupby("env_seed").abs_err.mean().dropna()
        fig, axs = grid_axes(1, 2)
        for ax, e, t in zip(axs[0], (err.idxmin(), err.idxmax()) if len(err) else (), ("best", "worst")):
            g = fam[fam.env_seed == e].groupby("N")[y].mean()
            ax.plot(g.index, g.values, "ko-", label="observed")
            p = h[(h.env_seed == e)]
            for o, gg in p.groupby("option"):
                ax.plot(gg.N, gg.pred, "x--", label=o)
            ax.set(xscale="log", title=f"{t} extrapolation: maze{e}", xlabel="N")
            ax.legend(fontsize=6)
        save(fig, out, "fig6_examples")
        feats = list(st.feature)
        fig, axs = grid_axes(1, len(feats), 3, 3)
        for ax, f in zip(axs[0], feats):
            ax.scatter(pe[f], pe.beta, s=12)
            ax.set(xlabel=f, ylabel="beta", title=f"rho={st.set_index('feature').spearman_beta[f]:.2f}")
        save(fig, out, "fig7_structure_vs_exponent", "measured structure; observational")
    if (out / "matched.csv").exists():
        m = pd.read_csv(out / "matched.csv")
        fig, axs = grid_axes(1, 3)
        for ax, c in zip(axs[0], ("improve_true", "d_true", "budget")):
            for o, g in m.groupby("optimizer"):
                t = g.groupby("level")[c].mean()
                ax.plot(t.index, t.values, marker="o", label=o)
            ax.set(title=f"{c} at matched imagined improvement", xlabel="imagined improvement (share of common max)")
        axs[0, 0].legend(fontsize=7)
        save(fig, out, "fig5_optimizers_matched", "budget: PG steps (exact gradients) or K for best-of-K")


# ------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("analyze", "plot", "reeval"))
    p.add_argument("exp")
    p.add_argument("sweeps", nargs="*")
    a = p.parse_args()
    if a.command == "reeval":
        return reeval(a.exp)
    fn = globals()[f"{a.command}_{a.exp}"]
    fn(a.sweeps) if a.command == "analyze" else fn()


if __name__ == "__main__":
    main()
