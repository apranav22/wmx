"""Phase-0 analysis and plots for exact tabular sweeps (docs/RUNNING.md §10). Reads finished runs only.
  python scripts/tabular_report.py analyze configs/tabular/controls.yaml
      -> results/analysis/tabular/<sweep>/runs.csv    one row per run (per-run summary, below)
                                          cells.csv   mean and 95% bootstrap CI over seeds per (condition, N)
                                          curves.csv  same per (condition, N, step)
  python scripts/tabular_report.py plot configs/tabular/controls.yaml   -> curves.png, summary.png (from the CSVs)

Ranking inversion vs systematic overestimation (per run, over its checkpoints):
  inversion_frac  share of checkpoint pairs i < j, both returns moved, where model and truth disagree on the direction
  eps_obs         largest true-return drop between checkpoints i < j while the model return rose
  overest_frac    share of checkpoints with J_model > J_true;  mean_gap  mean of J_model - J_true
A run can overestimate everywhere with no inversion (the ranking is right) or invert with a small mean gap.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sweep import expand
from wmx.exact import boot_ci, eps_obs

CURVE = ["J_true", "J_model", "gap", "d_true", "d_model", "gap_reward", "gap_transition", "gap_termination"]
CELL = ["gap0", "peak_improve", "d_star", "final_improve_true", "final_gap", "gap_increase", "mean_gap",
        "overest_frac", "inversion_frac", "eps_obs", "final_d_true", "tv_max", "final_tv_w_true", "final_unseen_true",
        "opt_s"]
COLORS = {"oracle": "tab:green", "fixed": "tab:gray", "learned": "tab:red"}


def summarize(df: pd.DataFrame) -> dict:
    jt, jm, d = (df[k].to_numpy(float) for k in ("J_true", "J_model", "d_true"))
    k, iu, r = int(np.argmax(jt)), np.triu_indices(len(jt), 1), df.iloc[-1]
    dm, dt = (x[None, :] - x[:, None] for x in (jm, jt))
    moved = (dm[iu] != 0) & (dt[iu] != 0)
    return dict(condition=r.condition, N=r.N, seed=r.seed, gap0=df.gap.iloc[0], peak_improve=jt[k] - jt[0],
                d_star=d[k], step_star=df.step.iloc[k], final_improve_true=r.improve_true,
                final_improve_model=r.improve_model, final_gap=r.gap, gap_increase=r.gap_increase,
                mean_gap=df.gap.mean(), overest_frac=(df.gap > 0).mean(),
                inversion_frac=float((dm[iu] * dt[iu] < 0)[moved].mean()) if moved.any() else np.nan,
                eps_obs=eps_obs(jt, jm), final_d_true=r.d_true, tv_max=r.tv_max, final_tv_w_true=r.tv_w_true,
                final_unseen_true=r.unseen_true, ceiling=r.ceiling, opt_s=r.opt_s, grad_evals=r.grad_evals,
                **{f"final_{c}": r[c] for c in ("gap_reward", "gap_transition", "gap_termination")})


def ci_table(df: pd.DataFrame, keys: list[str], cols: list[str], rng) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(keys):
        row = dict(zip(keys, key), n_seeds=g.seed.nunique())
        for c in cols:
            row[c], row[f"{c}_lo"], row[f"{c}_hi"] = boot_ci(g[c].to_numpy(float), rng, 1000)
        out.append(row)
    return pd.DataFrame(out)


def analyze(sweep: Path, out: Path) -> None:
    runs = [d for d, _ in expand(sweep) if (d / "done").exists()]
    if not runs:
        raise SystemExit(f"{sweep}: no finished runs")
    metrics = [pd.read_csv(d / "metrics.csv") for d in runs]
    rng = np.random.default_rng(0)
    per_run = pd.DataFrame([summarize(m) for m in metrics])
    per_run.to_csv(out / "runs.csv", index=False)
    ci_table(per_run, ["condition", "N"], CELL, rng).to_csv(out / "cells.csv", index=False)
    ci_table(pd.concat(metrics), ["condition", "N", "step"], CURVE, rng).to_csv(out / "curves.csv", index=False)
    print(f"{out}: {len(runs)} finished runs")


def band(ax, x, g, col, **kw):
    ax.plot(x, g[col], **kw)
    ax.fill_between(x, g[f"{col}_lo"], g[f"{col}_hi"], alpha=0.2, color=ax.lines[-1].get_color(), lw=0)


def plot(out: Path) -> None:
    cur, cell = pd.read_csv(out / "curves.csv"), pd.read_csv(out / "cells.csv")
    Ns = sorted(cur.N.unique())
    fig, axs = plt.subplots(len(Ns), 3, figsize=(15, 3.2 * len(Ns)), squeeze=False)
    for row, N in zip(axs, Ns):
        for cond, g in cur[cur.N == N].groupby("condition"):
            c = COLORS.get(cond)
            if cond == "fixed":   # one checkpoint: show pi0's true and model return as levels
                row[0].axhline(g.J_true.iloc[0], color=c, lw=1, label="fixed π₀: true")
                row[0].axhline(g.J_model.iloc[0], color=c, lw=1, ls="--", label="fixed π₀: model")
                continue
            band(row[0], g.step, g, "J_true", color=c, label=f"{cond}: true")
            row[0].plot(g.step, g.J_model, color=c, ls="--", label=f"{cond}: model")
            if cond == "learned":
                for p, ls in (("gap_reward", ":"), ("gap_transition", "-"), ("gap_termination", "-.")):
                    row[1].plot(g.step, g[p], ls=ls, color="k", label=p[4:])
                band(row[1], g.step, g, "gap", color=c, label="total gap")
                band(row[2], g.d_true, g, "J_true", color=c, label="true")
                row[2].plot(g.d_true, g.J_model, color=c, ls="--", label="model")
        row[0].set(title=f"N={N:,}: returns", xlabel="PG step", ylabel="return")
        row[1].set(title="learned: J_model − J_true and its parts", xlabel="PG step")
        row[2].set(title="learned: return vs d_true", xlabel="d_true")
        for ax in row:
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150)

    panels = [("fixed", "gap0", "fixed π₀: J_model − J_true"), ("learned", "final_gap", "learned: final gap"),
              ("learned", "eps_obs", "learned: ε*_obs (ranking inversion)"),
              ("learned", "inversion_frac", "learned: inverted pair share"),
              ("learned", "peak_improve", "learned: peak true improvement"), ("learned", "d_star", "learned: d*")]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (cond, col, title) in zip(axs.flat, panels):
        g = cell[cell.condition == cond].sort_values("N")
        ax.errorbar(g.N, g[col], yerr=[g[col] - g[f"{col}_lo"], g[f"{col}_hi"] - g[col]], marker="o",
                    color=COLORS[cond], capsize=3)
        ax.set(xscale="log", title=title, xlabel="N")
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=150)
    print(out / "curves.png", out / "summary.png")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("analyze", "plot"))
    p.add_argument("sweep", type=Path)
    a = p.parse_args()
    out = Path("results/analysis") / a.sweep.parent.name / a.sweep.stem
    out.mkdir(parents=True, exist_ok=True)
    analyze(a.sweep, out) if a.command == "analyze" else plot(out)


if __name__ == "__main__":
    main()
