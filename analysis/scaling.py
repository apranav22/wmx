"""Scaling analysis of one sweep (wmx.train.frozenlake schema).  Usage:
  python analysis/scaling.py results/runs/<sweep> [--x N] [--holdout VALUE] [--out reports/<sweep>]

Per run: d* (argmax of true return over d_real), peak gain, exploited (true return ends >= 20% below its peak),
no-peak (argmax at the last two checkpoints), and a Gao fit R(d) - R(0) = d(alpha - beta log d), which gives
d*_fit = exp(alpha/beta - 1) and gain_fit = beta d*_fit.

Pre-registered held-out test, per target y in {d*, d*_fit, gain}:
  valid cells   = frac exploited >= 0.5 and frac no-peak <= 0.1
  holdout       = largest valid x (or --holdout); needs >= 3 other valid cells
  fit           = log y = a + b log x on the other valid cells' seed means
  pass          = |obs - pred| <= 1.96 sqrt(SE_pred^2 + SE_obs^2), SE_pred by bootstrap over seeds in the fit cells
"""
import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import curve_fit

DROP_RULE, VALID_EXPLOITED, VALID_NO_PEAK, BOOT = 0.2, 0.5, 0.1, 2000
TARGETS = {"dstar": "d* (empirical)", "dstar_fit": "d* (Gao fit)", "gain": "peak gain"}


def gao(d, alpha, beta):
    return d * (alpha - beta * np.log(np.maximum(d, 1e-12)))


def per_run(run_dir: Path) -> dict:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    df = pd.read_csv(run_dir / "metrics.csv").sort_values("step")
    d, R = df.d_real.to_numpy(), df.true_return.to_numpy()
    i = int(R.argmax())
    row = dict(cfg, alpha=np.nan, beta=np.nan, r2=np.nan, dstar_fit=np.nan, gain_fit=np.nan, R0=R[0], peak=R[i], end=R[-1], imag_end=df.imagined_return.iloc[-1], dstar=d[i],
               d_end=d[-1], gain=R[i] - R[0], no_peak=i >= len(R) - 2,
               exploited=R[i] - R[-1] >= DROP_RULE * R[i], ceiling=df.ceiling_return.iloc[0])
    if (d > 0).sum() < 3:  # policy never left pi0 (e.g. no reward in the data): nothing to fit
        return row
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            (a, b), _ = curve_fit(gao, d[d > 0], (R - R[0])[d > 0], p0=(0.1, 0.05), maxfev=20000)
            y, yhat = R - R[0], gao(d, a, b)
            row |= dict(alpha=a, beta=b, r2=1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        row |= dict(dstar_fit=np.exp(a / b - 1), gain_fit=b * np.exp(a / b - 1)) if b > 0 else {}
    except RuntimeError:
        pass
    return row


def cell_table(runs: pd.DataFrame, x: str) -> pd.DataFrame:
    g = runs.groupby(x)
    t = g.agg(seeds=("seed", "size"), R0=("R0", "mean"), peak=("peak", "mean"), end=("end", "mean"),
              imag_end=("imag_end", "mean"), dstar=("dstar", "mean"), dstar_fit=("dstar_fit", "median"),
              gain=("gain", "mean"), r2=("r2", "median"), exploited=("exploited", "mean"),
              no_peak=("no_peak", "mean"), ceiling=("ceiling", "first"))
    t["dstar_se"] = g.dstar.sem()
    t["valid"] = (t.exploited >= VALID_EXPLOITED) & (t.no_peak <= VALID_NO_PEAK)
    return t


def stat(v: pd.Series, y: str) -> float:
    return v.median() if y == "dstar_fit" else v.mean()  # fitted d* has heavy tails


def holdout_test(runs: pd.DataFrame, t: pd.DataFrame, x: str, y: str, holdout, rng) -> dict | None:
    valid = t.index[t.valid].tolist()
    holdout = max(valid) if holdout is None and valid else holdout
    fit_x = [v for v in valid if v != holdout]
    if holdout not in t.index or len(fit_x) < 3:
        return None
    by = {v: runs.loc[runs[x] == v, y].dropna().to_numpy() for v in [*fit_x, holdout]}
    if min(len(a) for a in by.values()) < 2:
        return None
    lx = np.log(fit_x)
    fit = lambda means: np.polyfit(lx, np.log(means), 1)
    b, a = fit([stat(pd.Series(by[v]), y) for v in fit_x])
    pred = np.exp(a + b * np.log(holdout))
    boot = []
    for _ in range(BOOT):
        bb, aa = fit([stat(pd.Series(rng.choice(by[v], len(by[v]))), y) for v in fit_x])
        boot.append(np.exp(aa + bb * np.log(holdout)))
    obs_s = pd.Series(by[holdout])
    obs = stat(obs_s, y)
    se_obs = np.std([stat(pd.Series(rng.choice(by[holdout], len(by[holdout]))), y) for _ in range(BOOT)])
    se = np.hypot(np.std(boot), se_obs)
    return dict(target=y, exponent=b, fit_x=fit_x, holdout=holdout, pred=pred, obs=obs, se=se,
                z=(obs - pred) / se, passed=abs(obs - pred) <= 1.96 * se)


def markdown(t: pd.DataFrame) -> str:
    rows = [[t.index.name, *t.columns], ["---"] * (len(t.columns) + 1), *([i, *r] for i, r in zip(t.index, t.values))]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


def plot(t: pd.DataFrame, tests: list[dict], x: str, title: str, path: Path) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, y in zip(ax[:2], ["dstar", "gain"]):
        a.plot(t.index, t[y], "o-", label="seed mean")
        a.plot(t.index[t.valid], t[y][t.valid], "o", mfc="none", ms=10, label="valid cell")
        for r in (r for r in tests if r["target"] == y):
            xs = np.geomspace(min(r["fit_x"]), r["holdout"], 50)
            a.plot(xs, r["pred"] * (xs / r["holdout"]) ** r["exponent"], "--", label=f"fit, exponent {r['exponent']:.2f}")
            a.errorbar(r["holdout"], r["pred"], 1.96 * r["se"], fmt="s", capsize=3, label="held-out prediction")
        a.set(xscale="log", yscale="log", xlabel=x, ylabel=TARGETS[y])
        a.legend(fontsize=7)
    ax[2].plot(t.index, t.exploited, "o-", label="exploited")
    ax[2].plot(t.index, t.no_peak, "o-", label="no peak")
    ax[2].set(xscale="log", xlabel=x, ylabel="fraction of seeds", ylim=(-0.05, 1.05))
    ax[2].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("sweep_dir", type=Path)
    p.add_argument("--x", default="N")
    p.add_argument("--holdout", type=float)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    out = a.out or Path("reports") / a.sweep_dir.name
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    runs = pd.DataFrame([per_run(r) for r in sorted(a.sweep_dir.iterdir()) if (r / "done").exists()])
    runs.to_csv(out / "runs.csv", index=False)
    cfg_keys = yaml.safe_load(next(a.sweep_dir.glob("*/config.yaml")).read_text())
    groups = [k for k in cfg_keys if k not in ("seed", "exp", a.x) and runs[k].astype(str).nunique() > 1]

    lines = [f"# Scaling: {a.sweep_dir.name}", "", f"{len(runs)} runs. x = `{a.x}`. Rules: see `analysis/scaling.py`.", ""]
    for key, sub in runs.groupby(groups) if groups else [((), runs)]:
        name = ", ".join(f"{g}={v}" for g, v in zip(groups, np.atleast_1d(key))) or "all"
        t = cell_table(sub, a.x)
        tests = [r for y in TARGETS if (r := holdout_test(sub, t, a.x, y, a.holdout, rng))]
        lines += [f"## {name}", "", markdown(t.round(3)), ""]
        lines += ["| target | exponent | fit on | held out | predicted | observed | z | pass |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {TARGETS[r['target']]} | {r['exponent']:.3f} | {r['fit_x']} | {r['holdout']} | {r['pred']:.3f} "
                  f"| {r['obs']:.3f} | {r['z']:+.1f} | {'yes' if r['passed'] else 'no'} |" for r in tests]
        lines += ["" if tests else "Not enough valid cells for a held-out test.", ""]
        plot(t, tests, a.x, name, out / f"scaling_{name.replace(', ', '_').replace('=', '-')}.png")
    (out / "scaling.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
