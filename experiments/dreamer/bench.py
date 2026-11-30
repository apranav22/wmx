"""
Timing for budgeting GPU hours: world-model and actor-critic update rates per size / batch / precision on
synthetic Crafter-shaped batches, Crafter env steps/s on one CPU, and the GPU-hour estimates they imply.

Usage (on a GPU node; ~10-20 min):
  python experiments/dreamer/bench.py --out bench.jsonl
  python experiments/dreamer/bench.py --sizes size_xs --batches 4x16 --updates 3 --device cpu   # smoke
"""

import argparse
import json
import subprocess
import time

import numpy as np
import torch

from common import load_config, make_crafter_env
import models  # vendored


def synthetic_batch(config, rng):
    B, T, A = config.batch_size, config.batch_length, 17
    action = np.eye(A, dtype=np.float32)[rng.integers(0, A, (B, T))]
    is_first = np.zeros((B, T), np.float32)
    is_first[:, 0] = 1
    return {"image": rng.integers(0, 256, (B, T, 64, 64, 3), dtype=np.uint8), "action": action,
            "reward": rng.standard_normal((B, T)).astype(np.float32), "is_first": is_first,
            "is_terminal": np.zeros((B, T), np.float32), "discount": np.ones((B, T), np.float32)}


def rate(step, updates, device):
    step()  # warm-up (allocations, cudnn autotune)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(updates):
        step()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return updates / (time.time() - t)


def bench(size, batch, precision, args):
    B, T = map(int, batch.split("x"))
    config = load_config(["crafter", "crafter_ours", size, *args.extra],
                         ["--batch_size", str(B), "--batch_length", str(T), "--precision", str(precision),
                          "--device", args.device])
    config.num_actions = 17
    env = make_crafter_env(config, seed=0)
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    wm = models.WorldModel(env.observation_space, env.action_space, 0, config).to(config.device)
    behavior = models.ImagBehavior(config, wm).to(config.device)
    data = synthetic_batch(config, np.random.default_rng(0))
    reward_fn = lambda f, s, a: wm.heads["reward"](wm.dynamics.get_feat(s)).mode()
    starts = {}

    def wm_step():
        post, _, _ = wm._train(data)
        starts["post"] = {k: v.detach() for k, v in post.items()}

    wm_rate = rate(wm_step, args.updates, args.device)
    ac_rate = rate(lambda: behavior._train(starts["post"], reward_fn), args.updates, args.device)
    return {"size": size, "batch": batch, "precision": precision,
            "wm_params_M": round(sum(p.numel() for p in wm.parameters()) / 1e6, 2),
            "wm_updates_per_s": round(wm_rate, 2), "ac_updates_per_s": round(ac_rate, 2),
            "peak_gpu_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2) if args.device.startswith("cuda") else None}


def env_rate(steps):
    config = load_config(["crafter", "crafter_ours"], ["--device", "cpu"])
    env, rng = make_crafter_env(config, seed=0), np.random.default_rng(0)
    env.reset()
    t = time.time()
    for _ in range(steps):
        obs, _, done, _ = env.step({"action": np.eye(17, dtype=np.float32)[rng.integers(17)]})
        if done:
            env.reset()
    return steps / (time.time() - t)


def estimates(row, env_sps, args):
    """GPU hours for (a) online collection of args.collect_steps and (b) one frozen-model cell."""
    B, T = map(int, row["batch"].split("x"))
    online_updates = args.collect_steps * args.train_ratio / (B * T)  # each online update = WM + actor-critic
    online_h = (online_updates / (1 / (1 / row["wm_updates_per_s"] + 1 / row["ac_updates_per_s"]))
                + args.collect_steps / env_sps) / 3600
    cell_h = (args.wm_updates / row["wm_updates_per_s"] + args.bc_updates / row["wm_updates_per_s"]
              + args.ac_updates / row["ac_updates_per_s"]) / 3600
    return {"online_collect_h": round(online_h, 1), "frozen_cell_h_excl_eval": round(cell_h, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", default=["size_xs", "size_s", "size_m", "size_l"])
    p.add_argument("--batches", nargs="+", default=["16x64", "32x64"], help="batch_size x batch_length")
    p.add_argument("--precisions", nargs="+", type=int, default=[32, 16])
    p.add_argument("--updates", type=int, default=30, help="timed updates per setting")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--env_steps", type=int, default=5000)
    p.add_argument("--collect_steps", type=float, default=1.1e6)
    p.add_argument("--train_ratio", type=float, default=128)
    p.add_argument("--wm_updates", type=int, default=20_000)
    p.add_argument("--bc_updates", type=int, default=5_000)
    p.add_argument("--ac_updates", type=int, default=41_000)
    p.add_argument("--out", default="bench.jsonl")
    args = p.parse_args()

    torch.distributions.Distribution.set_default_validate_args(False)
    out = open(args.out, "a")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip() if args.device.startswith("cuda") else "cpu"
    env_sps = env_rate(args.env_steps)
    head = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "env_steps_per_s": round(env_sps)}
    print(json.dumps(head), flush=True)
    out.write(json.dumps(head) + "\n")
    for size in args.sizes:
        for batch in args.batches:
            for precision in args.precisions:
                try:
                    row = bench(size, batch, precision, args)
                    row |= estimates(row, env_sps, args)
                except torch.cuda.OutOfMemoryError:
                    row = {"size": size, "batch": batch, "precision": precision, "error": "OOM"}
                    torch.cuda.empty_cache()
                print(json.dumps(row), flush=True)
                out.write(json.dumps(row) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
