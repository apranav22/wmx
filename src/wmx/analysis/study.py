"""Analysis library for study E1-E6 (docs/METRICS.md "Study analysis"). Pure functions; scripts/study.py does I/O.

Per-run summary (one optimisation run = one unit; checkpoints are never treated as independent):
  peak        k = first argmax of J_true. status: identified (J_true falls after k by >= thr), censored (k = last
              checkpoint: the peak may lie beyond the observed range), unidentified (a peak inside the range but no
              decline >= thr). thr = decline_frac * (ceiling - J_true[0]), and > 0. d_peak is nan unless identified;
              d_peak_lower = d_true[k] is kept for censored runs. Nothing is set to the last checkpoint by default.
  eps_obs     chronological maximum observed inversion (wmx.exact.eps_obs); meaningful if >= inversion_frac * (ceiling -
              J_true[0]) and > 0. pair_inv: unrestricted pairwise ranking-inversion share (wmx.exact.pair_inversions).
  drawdown    max_j (max_{i<=j} J_true[i] - J_true[j]);  first_decline_step: first step with running drawdown >= thr.
  gap_dref    J_model - J_true at the first chronological crossing of d_true = d_ref (linear interpolation between the
              two checkpoints around it); nan when the run never reaches d_ref (no extrapolation).
"""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from wmx.analysis.fits import fit_form
from wmx.exact import eps_obs, pair_inversions

CONST = ["ceiling", "tv_max", "tv_max_seen", "tv_w_data", "n_seen_sa", "coverage", "n_data_b", "n_floor",
         "shortest_path", "bottlenecks", "hazard_exposure", "hazard_density", "wall_density"]


def summarize_run(df: pd.DataFrame, P: dict) -> dict:
    jt, jm, d, st = (df[k].to_numpy(float) for k in ("J_true", "J_model", "d_true", "step"))
    gap, ceil = jm - jt, float(df.ceiling.iloc[0])
    thr = max(P["decline_frac"] * (ceil - jt[0]), 1e-12)
    k = int(np.argmax(jt))
    fall = jt[k] - jt[k:].min()
    status = "censored" if k == len(jt) - 1 else "identified" if fall >= thr else "unidentified"
    dd = np.maximum.accumulate(jt) - jt
    first = np.flatnonzero(dd >= thr)
    cross = np.flatnonzero(d >= P["d_ref"])
    if len(cross) == 0:
        g_ref = np.nan
    elif cross[0] == 0:
        g_ref = gap[0]
    else:
        j = cross[0]
        w = (P["d_ref"] - d[j - 1]) / (d[j] - d[j - 1])
        g_ref = gap[j - 1] + w * (gap[j] - gap[j - 1])
    e = eps_obs(jt, jm)
    out = dict(J0_true=jt[0], J0_model=jm[0], gap0=gap[0], J_peak=jt[k], peak_improve=jt[k] - jt[0],
               peak_status=status, d_peak=d[k] if status == "identified" else np.nan, d_peak_lower=d[k],
               step_peak=st[k], eps_obs=e, meaningful=bool(e > 0 and e >= P["inversion_frac"] * (ceil - jt[0])),
               pair_inv=pair_inversions(jt, jm), drawdown=dd.max(), max_gap=gap.max(),
               max_gap_increase=(gap - gap[0]).max(), first_decline_step=st[first[0]] if len(first) else np.nan,
               gap_dref=g_ref, dref_reached=bool(len(cross)), d_final=d[-1], final_improve=jt[-1] - jt[0],
               final_gap=gap[-1], tv_w_true_peak=df.tv_w_true.iloc[k], tv_w_true_final=df.tv_w_true.iloc[-1],
               unseen_true_final=df.unseen_true.iloc[-1], opt_s=df.opt_s.iloc[-1])
    return out | {c: df[c].iloc[0] for c in CONST if c in df}


def cluster_ci(runs: pd.DataFrame, keys: list[str], cols: list[str], cluster: str, rng: np.random.Generator,
               n_boot: int) -> pd.DataFrame:
    """Mean and 95% percentile bootstrap CI per group, resampling whole clusters (e.g. data seeds) with the SAME
    resample for every group, so dependence across groups (nested datasets, paired seeds) is preserved."""
    out = None
    for c in cols:
        tab = runs.pivot_table(index=keys, columns=cluster, values=c, aggfunc="mean")
        v = tab.to_numpy(float)
        idx = rng.integers(v.shape[1], size=(n_boot, v.shape[1]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            boot = np.nanmean(v[:, idx], -1)                      # (G, n_boot)
            lo, hi = np.nanpercentile(boot, [2.5, 97.5], 1)
        t = pd.DataFrame({c: np.nanmean(v, 1) if v.size else np.nan, f"{c}_lo": lo, f"{c}_hi": hi,
                          f"{c}_n": np.isfinite(v).sum(1)}, index=tab.index)
        out = t if out is None else out.join(t, how="outer")
    return out.reset_index()


# ------------------------------------------------------------------ scaling in N (E3, E6)
X0 = 1e3   # N is scaled by X0 inside every form


def _broken(N, a, a1, a2, lnb):
    x, xb = N / X0, np.exp(lnb)
    return np.where(x <= xb, a * x ** (-a1), a * xb ** (-a1) * (x / xb) ** (-a2))


N_FORMS = {   # name: (f(N, *p), p0(y), bounds)
    "const": (lambda N, c: c + 0 * N, lambda y: [np.mean(y)], (-np.inf, np.inf)),
    "log": (lambda N, a, b: a + b * np.log(N / X0), lambda y: [np.mean(y), 0.0], (-np.inf, np.inf)),
    "power": (lambda N, b, beta: b * (N / X0) ** (-beta), lambda y: [np.mean(y), 0.5], ([-np.inf, -5], [np.inf, 5])),
    "power_c": (lambda N, a, alpha, c: a * (N / X0) ** (-alpha) + c, lambda y: [np.mean(y), 0.5, 0.0],
                ([-np.inf, 0, -np.inf], [np.inf, 5, np.inf])),
    "logistic": (lambda N, c0, c1, k, m: c0 + c1 / (1 + np.exp(-k * (np.log(N / X0) - m))),
                 lambda y: [np.min(y), np.ptp(y) + 1e-9, 1.0, 0.0], ([-np.inf, -np.inf, 0, -10], [np.inf, np.inf, 20, 10])),
    "broken": (_broken, lambda y: [np.mean(y), 0.5, 0.5, 1.0], ([-np.inf, -5, -5, -3], [np.inf, 5, 5, 6])),
}


def fit_N(form: str, N: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """Least-squares parameters of y ~ form(N) over all per-run points (each run one point); None if the fit fails or
    there are fewer points than parameters + 1."""
    f, p0, bounds = N_FORMS[form]
    ok = np.isfinite(y)
    N, y = N[ok], y[ok]
    if len(y) <= len(p0(y)) or len(np.unique(N)) < min(len(p0(y)), 3):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, _ = curve_fit(f, N, y, p0=p0(y), bounds=bounds, maxfev=2000)   # non-converging fits are discarded anyway
        return p if np.all(np.isfinite(p)) else None
    except (RuntimeError, ValueError):
        return None


def validate_N(runs: pd.DataFrame, metric: str, split: dict, cluster: str, rng: np.random.Generator,
               n_boot: int) -> pd.DataFrame:
    """Fit every form on N <= split['fit_max'], pick the form with the smallest |mean error| at split['select'] (that
    N is used for nothing else), and predict split['test']. Prediction intervals: refits on cluster-bootstrap
    resamples of the training runs. Held-out N never enter fitting or selection. One row per (form, test N)."""
    tr = runs[runs.N <= split["fit_max"]]
    obs = runs.groupby("N")[metric].mean()
    rows = []
    for form, (f, *_) in N_FORMS.items():
        p = fit_N(form, tr.N.to_numpy(float), tr[metric].to_numpy(float))
        sel_err = float(abs(f(float(split["select"]), *p) - obs.get(split["select"], np.nan))) if p is not None else np.nan
        parts = {c: (g.N.to_numpy(float), g[metric].to_numpy(float)) for c, g in tr.groupby(cluster)}
        cl, boots = list(parts), []
        for _ in range(n_boot if p is not None else 0):
            pick = [parts[cl[i]] for i in rng.integers(len(cl), size=len(cl))]
            q = fit_N(form, np.concatenate([x for x, _ in pick]), np.concatenate([y for _, y in pick]))
            if q is not None:
                boots.append([float(f(float(n), *q)) for n in split["test"]])
        boots = np.array(boots).reshape(-1, len(split["test"]))
        for i, n in enumerate(split["test"]):
            pred, o = (float(f(float(n), *p)) if p is not None else np.nan), float(obs.get(n, np.nan))
            lo, hi = np.percentile(boots[:, i], [2.5, 97.5]) if len(boots) > 1 else (np.nan, np.nan)
            rows.append(dict(metric=metric, form=form, ok=p is not None, params=None if p is None else p.tolist(),
                             n_train=int(tr[metric].notna().sum()), n_dropped=int(tr[metric].isna().sum()),
                             sel_err=sel_err, test_N=n, pred=pred, lo=lo, hi=hi, obs=o, abs_err=abs(pred - o),
                             rel_err=abs(pred - o) / abs(o) if o else np.nan, covered=bool(lo <= o <= hi),
                             boot_ok=len(boots) / max(n_boot, 1)))
    out = pd.DataFrame(rows)
    if out.sel_err.notna().any():
        out["chosen"] = out.form == out.loc[out.sel_err.idxmin(), "form"]
    else:
        out["chosen"] = False
    return out


# ------------------------------------------------------------------ functional forms in d (E5)

def _sat(d, A, a, B, b):
    return A * (1 - np.exp(-a * d)) - B * (1 - np.exp(-b * d))


def _msat(d, A, a):
    return A * (1 - np.exp(-a * d))


def _pw(d, a, b, db):
    return np.where(d <= db, a * d, a * db - b * (d - db))


D_FORMS = {   # all pass through 0 at d = 0 except const (the "no change" baseline, value 0)
    "rl": None, "quad": None,                                                     # linear least squares (fits.py)
    "linear": (lambda d, a: a * d, [0.1], (-np.inf, np.inf)),
    "msat": (_msat, [0.1, 1.0], ([-np.inf, 0], [np.inf, 100])),
    "sat": (_sat, [0.2, 2.0, 0.1, 0.5], ([0, 0, 0, 0], [np.inf, 100, np.inf, 100])),
    "piecewise": (_pw, [0.1, 0.1, 0.5], ([-np.inf, -np.inf, 0], [np.inf, np.inf, np.inf])),
    "const": "zero",
}


def fit_d(form: str, d: np.ndarray, y: np.ndarray):
    """Fit y = dJ_true(d) for one form; returns a predictor d -> y, or None on failure."""
    if form == "const":
        return lambda x: np.zeros_like(np.asarray(x, float))
    if form in ("rl", "quad"):
        if len(d) < 3:
            return None
        r = fit_form(d, y, "rl" if form == "rl" else "bon")
        a, b = r["alpha"], r["beta"]
        return (lambda x: a * x - b * np.where(x > 0, x * np.log(np.where(x > 0, x, 1)), 0)) if form == "rl" else (
            lambda x: a * x - b * x ** 2)
    f, p0, bounds = D_FORMS[form]
    if len(d) <= len(p0):
        return None
    if form == "piecewise":
        p0 = [p0[0], p0[1], float(np.median(d)) or 0.5]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, _ = curve_fit(f, d, y, p0=p0, bounds=bounds, maxfev=20000)
        return lambda x: f(np.asarray(x, float), *p)
    except (RuntimeError, ValueError):
        return None


def extrapolate_run(df: pd.DataFrame, fit_frac: float, grid: int = 400) -> list[dict]:
    """Within-run extrapolation: fit each d-form on checkpoints with step <= fit_frac * last step (chronological prefix),
    predict the rest. Peak quantities of a prediction come from a dense grid over the observed d range of the run."""
    d, y, st = df.d_true.to_numpy(float), df.improve_true.to_numpy(float), df.step.to_numpy(float)
    cut = st <= fit_frac * st[-1]
    k = int(np.argmax(y))
    dg = np.linspace(0, d.max(), grid)
    rows = []
    for form in D_FORMS:
        f = fit_d(form, d[cut], y[cut])
        if f is None:
            rows.append(dict(form=form, ok=False))
            continue
        yg, rest = f(dg), ~cut
        rows.append(dict(form=form, ok=True, n_fit=int(cut.sum()),
                         rmse_heldout=float(np.sqrt(np.mean((f(d[rest]) - y[rest]) ** 2))) if rest.any() else np.nan,
                         rmse_fit=float(np.sqrt(np.mean((f(d[cut]) - y[cut]) ** 2))),
                         pred_peak=float(yg.max()), obs_peak=float(y[k]), pred_d_peak=float(dg[np.argmax(yg)]),
                         obs_d_peak=float(d[k]), pred_final=float(f(d[-1:])[0]), obs_final=float(y[-1])))
    return rows


def path_dependence(df: pd.DataFrame, n_bins: int = 20) -> dict:
    """Diagnostics of d as a progress measure for one run: share of checkpoints where d decreased, the largest jump
    in d and in J_true between consecutive checkpoints, and the spread of J_true among checkpoints with similar d."""
    d, y = df.d_true.to_numpy(float), df.J_true.to_numpy(float)
    bins = np.digitize(d, np.linspace(0, d.max() + 1e-12, n_bins + 1))
    spread = [np.ptp(y[bins == b]) for b in np.unique(bins) if (bins == b).sum() > 1]
    return dict(d_decrease_frac=float(np.mean(np.diff(d) < -1e-12)) if len(d) > 1 else np.nan,
                max_d_jump=float(np.abs(np.diff(d)).max(initial=0)), max_J_jump=float(np.abs(np.diff(y)).max(initial=0)),
                same_d_J_spread=float(np.max(spread)) if spread else 0.0,
                route_switches=int((df.route != df.route.shift()).iloc[1:].sum())
                if "route" in df and df.route.notna().all() else np.nan)
