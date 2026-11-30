"""
Print a compact progress table from a Dreamer run's metrics.jsonl.

Rows are bins of environment steps. Train columns average the episodes that
finished in the bin; eval and world-model columns average the rows logged in it.

Usage:
  python experiments/dreamer/summarize.py runs/online_s            # 10 bins
  python experiments/dreamer/summarize.py runs/online_s --bin 50000
  python experiments/dreamer/summarize.py runs/online_s --achievements
"""

import argparse
import json
import math
import pathlib

import numpy as np

COLUMNS = [  # (header, metrics key, format)
    ("ep", "train_episodes", "{:.0f}"),
    ("train_ret", "train_return", "{:.2f}"),
    ("train_len", "train_length", "{:.0f}"),
    ("score%", "crafter_score", "{:.2f}"),
    ("eval_ret", "eval_return", "{:.2f}"),
    ("eval_score%", "eval_crafter_score", "{:.2f}"),
    ("img_loss", "image_loss", "{:.1f}"),
    ("rew_loss", "reward_loss", "{:.3f}"),
    ("cont_loss", "cont_loss", "{:.4f}"),
    ("kl", "kl", "{:.2f}"),
    ("ent", "actor_entropy", "{:.2f}"),
    ("updates", "update_count", "{:.0f}"),
    ("fps", "fps", "{:.1f}"),
]


def load_rows(run):
    path = pathlib.Path(run) / "metrics.jsonl"
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(rows, bin_size):
    last_step = max(r["step"] for r in rows)
    if not bin_size:
        bin_size = max(1, 10 ** math.floor(math.log10(max(last_step, 10) / 10)))
        while last_step / bin_size > 12:
            bin_size *= 2
    bins = {}
    for r in rows:
        bins.setdefault(int(r["step"] // bin_size), []).append(r)
    table = []
    for b in sorted(bins):
        out = {"step": (b + 1) * bin_size}
        for header, key, _ in COLUMNS:
            vals = [r[key] for r in bins[b] if key in r and not (key == "fps" and r[key] == 0)]
            if key in ("crafter_score", "train_episodes", "update_count"):
                out[header] = vals[-1] if vals else None  # rolling or cumulative already
            else:
                out[header] = float(np.mean(vals)) if vals else None
        table.append(out)
    return table, bin_size


def print_table(table):
    headers = ["step"] + [h for h, _, _ in COLUMNS]
    fmts = {"step": "{:,.0f}", **{h: f for h, _, f in COLUMNS}}
    cells = [[fmts[h].format(row[h]) if row[h] is not None else "-" for h in headers]
             for row in table]
    widths = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(headers)]
    print("  ".join(h.rjust(w) for h, w in zip(headers, widths)))
    for c in cells:
        print("  ".join(v.rjust(w) for v, w in zip(c, widths)))


def print_achievements(rows):
    last = {}
    for prefix in ("success/", "eval_success/"):
        for r in rows:
            for k, v in r.items():
                if k.startswith(prefix):
                    last[k] = v
    if not last:
        print("\nno achievement metrics yet")
        return
    names = sorted({k.split("/", 1)[1] for k in last})
    print(f"\n{'achievement':<20} {'train%':>7} {'eval%':>7}   (latest values)")
    for n in names:
        tr, ev = last.get(f"success/{n}"), last.get(f"eval_success/{n}")
        fmt = lambda v: f"{100 * v:7.1f}" if v is not None else "      -"
        print(f"{n:<20} {fmt(tr)} {fmt(ev)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("run", help="logdir containing metrics.jsonl")
    parser.add_argument("--bin", type=int, default=0, help="env steps per row (default: auto)")
    parser.add_argument("--achievements", action="store_true", help="per-achievement success")
    args = parser.parse_args()
    rows = load_rows(args.run)
    if not rows:
        raise SystemExit("metrics.jsonl is empty")
    table, bin_size = summarize(rows, args.bin)
    print(f"{args.run}: {len(rows)} rows, last step {max(r['step'] for r in rows):,}, "
          f"bin {bin_size:,} steps")
    print_table(table)
    if args.achievements:
        print_achievements(rows)


if __name__ == "__main__":
    main()
