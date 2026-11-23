"""FrozenLake world-model exploitation sweeps (CPU, exact tabular).

Examples:
  python scripts/frozenlake_sweep.py --name main
  python scripts/frozenlake_sweep.py --name fill --fills self hole --Ns 500 2000 10000
  python scripts/frozenlake_sweep.py --name gamma --gammas 0.9 0.95 0.98
Output: results/frozenlake/<name>.csv (one row per logged optimisation checkpoint).
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wmx.tabular.frozenlake import Config, run, run_bon  # noqa: E402

DEFAULT_NS = [500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]


def _job(kw):
    kw = dict(kw)
    if kw.pop("bon", False):
        return run_bon(Config(**kw), reps=kw_bon_reps)
    return run(Config(**kw))


kw_bon_reps = 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--Ns", type=int, nargs="+", default=DEFAULT_NS)
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--fills", nargs="+", default=["uniform"])
    p.add_argument("--gammas", type=float, nargs="+", default=[0.99])
    p.add_argument("--eps", type=float, default=0.2)
    p.add_argument("--eta", type=float, default=0.05)
    p.add_argument("--iters", type=int, default=8000)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--Hs", type=int, nargs="+", default=[0])
    p.add_argument("--boots", nargs="+", default=["data"])
    p.add_argument("--lams", type=float, nargs="+", default=[0.0])
    p.add_argument("--epss", type=float, nargs="+", default=None)
    p.add_argument("--rewards", nargs="+", default=["sparse"])
    p.add_argument("--det", action="store_true", help="non-slippery dynamics")
    p.add_argument("--bon", action="store_true", help="best-of-n open-loop planning")
    p.add_argument("--seed0", type=int, default=0)
    a = p.parse_args()

    epss = a.epss if a.epss is not None else [a.eps]
    jobs = []
    for N, s, f, g, H, b, lam, e, rw in itertools.product(
            a.Ns, range(a.seed0, a.seed0 + a.seeds), a.fills, a.gammas, a.Hs, a.boots, a.lams,
            epss, a.rewards):
        if H == 0 and b != a.boots[0]:
            continue
        kw = dict(N=N, seed=s, fill=f, gamma=g, eps=e, slippery=not a.det, reward=rw)
        if a.bon:
            kw["bon"] = True
        else:
            kw.update(eta=a.eta, iters=a.iters, H=H, boot=b, lam=lam)
        jobs.append(kw)
    out = Path(__file__).resolve().parents[1] / "results" / "frozenlake"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=2), 1):
            rows.extend(r)
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} runs  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values(["N", "seed", "iter"])
    df.to_csv(out / f"{a.name}.csv", index=False)
    print("wrote", out / f"{a.name}.csv", len(df), "rows")


if __name__ == "__main__":
    main()
