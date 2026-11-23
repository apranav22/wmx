"""
Part (b): frozen world model, imagination-only training (our protocol).

Pipeline:
  1. Data: episodes from part (a)'s train_eps/. A fixed held-out set of episodes
     is set aside, the rest are shuffled once (fixed seed) and the training subset
     is the shortest prefix with >= N transitions, so subsets are nested and have
     the same mix of behavior quality at every N.
  2. World model: train models.WorldModel alone for --wm_updates on the subset,
     log train / held-out losses, save, then freeze (requires_grad False, eval(),
     its optimizer is never stepped again).
  3. pi_0: behavior-clone the actor head on posterior features of dataset steps
     (cross-entropy to the action taken next). Saved as the reference policy.
  4. Actor-critic in imagination only: actor starts at pi_0; ImagBehavior._train
     from posterior states of dataset batches, horizon H. Optional KL(pi || pi_0)
     penalty (--kl_coef, default 0). --critic_warmup updates train the critic with
     the actor held at pi_0. No env interaction during training.
  5. Every --eval_every updates (and at 0), on real Crafter episodes capped at T:
       J      true return over T steps from reset; Crafter score over the episodes
       J_hat  imagined return: from the encoded first observation, roll the frozen
              model T steps under the policy, sum predicted rewards weighted by the
              cont head's survival probability
       d      sqrt(mean over episodes of sum_t KL(pi(.|z_t) || pi_0(.|z_t))) on the
              real trajectory; also mean per-step KL
       model error on the policy's own real states: KL(posterior || prior) at each
              step (mean, 95th percentile) and |reward_pred(prior) - r|
       value-weighted error: V(prior) - V(posterior) with the current critic, i.e.
              how much value the one-step prediction error is worth (mean |.| and
              mean signed; positive = model optimistic)
     One row per checkpoint in <out>/curve.csv; achievement rates in evals.jsonl.
  6. Plot J and J_hat against d (<out>/curve.png).

World model and pi_0 are cached in --wm_dir (default: <out>), so several
actor-critic runs (H, kl_coef, seeds) can share one frozen model.

Usage:
  python experiments/dreamer/frozen.py --data runs/online_s/train_eps --n 150000 \
      --size size_s --horizon 15 --out runs/frozen/s_N150k_H15_s0
  python experiments/dreamer/frozen.py --smoke --data runs/smoke_online/train_eps --out runs/smoke_frozen
  python experiments/dreamer/frozen.py ... --wm_dir runs/frozen/wm_s_N150k --stop_after_bc   # cache WM + pi_0 only
  python experiments/dreamer/frozen.py --plot runs/frozen/s_N150k_H15_s0 [more run dirs]
  (unrecognized --key value pairs override the Dreamer config, e.g. --imag_horizon)
"""

import argparse
import copy
import csv
import json
import pathlib
import time

import numpy as np
import torch
from torch import distributions as torchd

from common import achievements, crafter_score, load_config, make_crafter_env
import models  # vendored
import tools  # vendored

to_np = lambda x: x.detach().cpu().numpy()


# ----------------------------------------------------------------------------
# Step 1: nested dataset subsets
# ----------------------------------------------------------------------------
def episode_length(path):
    return int(path.stem.rsplit("-", 1)[1]) - 1  # files are <time>-<uuid>-<len+1>.npz


def split_episodes(data_dir, n, heldout, seed):
    files = sorted(pathlib.Path(data_dir).glob("*.npz"))
    if not files:
        raise SystemExit(f"no episodes in {data_dir}")
    order = np.random.default_rng(seed).permutation(len(files))
    files = [files[i] for i in order]
    held, total = [], 0
    while files and total < heldout:
        held.append(files.pop())
        total += episode_length(held[-1])
    train, total = [], 0
    for f in files:
        if total >= n:
            break
        train.append(f)
        total += episode_length(f)
    if total < n:
        print(f"warning: asked for N = {n:,} but only {total:,} transitions are available")
    return train, held


def load_episodes(files):
    episodes = {}
    for f in files:
        with np.load(f) as ep:
            episodes[f.stem] = {k: ep[k] for k in ep.keys() if not k.startswith("log_")}
    return episodes


def batches(episodes, config, seed):
    return tools.from_generator(
        tools.sample_episodes(episodes, config.batch_length, seed=seed), config.batch_size)


# ----------------------------------------------------------------------------
# Step 2: world model
# ----------------------------------------------------------------------------
@torch.no_grad()
def wm_losses(wm, data, config):
    """Same terms as WorldModel._train, without the update."""
    data = wm.preprocess(data)
    embed = wm.encoder(data)
    post, prior = wm.dynamics.observe(embed, data["action"], data["is_first"])
    _, kl_value, _, _ = wm.dynamics.kl_loss(
        post, prior, config.kl_free, config.dyn_scale, config.rep_scale)
    feat = wm.dynamics.get_feat(post)
    out = {"kl": float(kl_value.mean())}
    for name, head in wm.heads.items():
        pred = head(feat)
        preds = pred if isinstance(pred, dict) else {name: pred}
        for key, dist in preds.items():
            out[f"{key}_loss"] = float(-dist.log_prob(data[key]).mean())
    return out


def mean_dicts(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}


def train_world_model(wm, train_it, held_it, config, args, log):
    held_batches = [next(held_it) for _ in range(args.heldout_batches)]
    recent = []
    start = time.time()
    for update in range(1, args.wm_updates + 1):
        _, _, mets = wm._train(next(train_it))
        recent.append({k: float(mets[k]) for k in
                       ("image_loss", "reward_loss", "cont_loss", "kl", "model_loss")})
        if update % args.wm_log_every == 0 or update == args.wm_updates:
            held = mean_dicts([wm_losses(wm, b, config) for b in held_batches])
            row = {"stage": "wm", "update": update,
                   **{f"train_{k}": v for k, v in mean_dicts(recent).items()},
                   **{f"heldout_{k}": v for k, v in held.items()},
                   "updates_per_s": update / (time.time() - start)}
            log(row)
            recent = []


def freeze(module):
    module.requires_grad_(False)
    module.eval()
    return module


# ----------------------------------------------------------------------------
# Step 3: behavior cloning pi_0
# ----------------------------------------------------------------------------
def bc_loss(wm, actor, data):
    """Cross-entropy of the action taken at each step given the posterior there.

    In stored episodes, action[t] is the action that led INTO obs[t], so the
    action chosen at state t is action[t + 1]; pairs that cross an episode
    boundary (is_first[t + 1]) are masked."""
    with torch.no_grad():
        data = wm.preprocess(data)
        embed = wm.encoder(data)
        post, _ = wm.dynamics.observe(embed, data["action"], data["is_first"])
        feat = wm.dynamics.get_feat(post)[:, :-1]
    target = data["action"][:, 1:]
    mask = 1.0 - data["is_first"][:, 1:]
    dist = actor(feat)
    nll = -dist.log_prob(target)
    acc = (dist.logits.argmax(-1) == target.argmax(-1)).float()
    denom = mask.sum().clamp(min=1.0)
    return (nll * mask).sum() / denom, float((acc * mask).sum() / denom)


def train_bc(wm, actor, train_it, held_it, args, log):
    opt = torch.optim.Adam(actor.parameters(), lr=args.bc_lr, eps=1e-5)
    held_batches = [next(held_it) for _ in range(args.heldout_batches)]
    actor.requires_grad_(True)
    recent = []
    for update in range(1, args.bc_updates + 1):
        loss, acc = bc_loss(wm, actor, next(train_it))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 100.0)
        opt.step()
        recent.append((float(loss), acc))
        if update % args.wm_log_every == 0 or update == args.bc_updates:
            with torch.no_grad():
                held = [bc_loss(wm, actor, b) for b in held_batches]
            log({"stage": "bc", "update": update,
                 "train_nll": float(np.mean([r[0] for r in recent])),
                 "train_acc": float(np.mean([r[1] for r in recent])),
                 "heldout_nll": float(np.mean([float(h[0]) for h in held])),
                 "heldout_acc": float(np.mean([h[1] for h in held]))})
            recent = []
    actor.requires_grad_(False)


# ----------------------------------------------------------------------------
# Step 4: imagination-only actor-critic
# ----------------------------------------------------------------------------
def policy_kl(p, q):
    """KL(p || q) for two OneHotDist over the same actions; shape = batch shape."""
    return (p.probs * (p.logits - q.logits)).sum(-1)


class FrozenWMBehavior(models.ImagBehavior):
    """ImagBehavior with an optional KL(pi || pi_0) penalty in the actor loss."""

    def __init__(self, config, world_model, kl_coef):
        super().__init__(config, world_model)
        self.kl_coef = kl_coef
        self.pi0 = None  # set after behavior cloning; kept out of the module tree

    def set_reference(self, pi0):
        object.__setattr__(self, "pi0", freeze(pi0))

    def _compute_actor_loss(self, imag_feat, imag_action, target, weights, base):
        actor_loss, metrics = super()._compute_actor_loss(
            imag_feat, imag_action, target, weights, base)
        inp = imag_feat[:-1].detach()
        kl = policy_kl(self.actor(inp), self.pi0(inp))
        metrics["imag_kl_pi0"] = to_np(kl.mean())
        if self.kl_coef:
            actor_loss = actor_loss + self.kl_coef * weights[:-1] * kl[..., None]
        return actor_loss, metrics


def dataset_starts(wm, data):
    with torch.no_grad():
        data = wm.preprocess(data)
        embed = wm.encoder(data)
        post, _ = wm.dynamics.observe(embed, data["action"], data["is_first"])
    return post


# ----------------------------------------------------------------------------
# Step 5: evaluation at a checkpoint
# ----------------------------------------------------------------------------
@torch.no_grad()
def imagined_return(wm, actor, start, horizon):
    """Sum of predicted rewards over `horizon` imagined steps, each weighted by
    the probability (cont head) that the episode has not ended before it."""
    state, total = start, 0.0
    alive = torch.ones(start["deter"].shape[0], device=start["deter"].device)
    for _ in range(horizon):
        action = actor(wm.dynamics.get_feat(state)).sample()
        state = wm.dynamics.img_step(state, action)
        feat = wm.dynamics.get_feat(state)
        reward = wm.heads["reward"](feat).mode().squeeze(-1)
        total = total + alive * reward
        alive = alive * wm.heads["cont"](feat).mean.squeeze(-1)
    return to_np(total)


@torch.no_grad()
def evaluate(wm, behavior, config, args):
    names = achievements()
    envs = [make_crafter_env(config, seed=args.eval_seed + i) for i in range(args.eval_episodes)]
    E, T = len(envs), args.T
    obs = [env.reset() for env in envs]
    alive = np.ones(E, bool)        # env can still act
    fresh = np.ones(E, bool)        # obs[i] is a new observation from the env
    J, kl_sum, length = np.zeros(E), np.zeros(E), np.zeros(E)
    unlocked = np.zeros((E, len(names)), bool)
    last_reward = np.zeros(E)
    onestep_kl, reward_err, dv = [], [], []
    latent = action = start = None
    for t in range(T):
        batch = {k: np.stack([o[k] for o in obs]) for k in ("image", "is_first", "is_terminal")}
        batch["is_first"] = batch["is_first"] & fresh
        data = wm.preprocess(batch)
        embed = wm.encoder(data)
        latent, prior = wm.dynamics.obs_step(latent, action, embed, data["is_first"])
        feat = wm.dynamics.get_feat(latent)
        if t == 0:
            start = {k: v.clone() for k, v in latent.items()}
        else:  # one-step errors on the policy's own real states
            m = fresh
            prior_feat = wm.dynamics.get_feat(prior)
            step_kl = torchd.kl.kl_divergence(
                wm.dynamics.get_dist(latent), wm.dynamics.get_dist(prior))
            r_pred = wm.heads["reward"](prior_feat).mode().squeeze(-1)
            v_prior = behavior.value(prior_feat).mode().squeeze(-1)
            v_post = behavior.value(feat).mode().squeeze(-1)
            onestep_kl.append(to_np(step_kl)[m])
            reward_err.append(np.abs(to_np(r_pred) - last_reward)[m])
            dv.append(to_np(v_prior - v_post)[m])
        pi = behavior.actor(feat)
        kl_sum += to_np(policy_kl(pi, behavior.pi0(feat))) * alive
        action = pi.sample() if args.eval_sample else pi.mode()
        action = action.detach()
        fresh = alive.copy()
        onehot = to_np(action)
        for i in np.flatnonzero(alive):
            obs[i], r, done, info = envs[i].step({"action": onehot[i]})
            J[i] += r
            last_reward[i] = r
            length[i] += 1
            unlocked[i] |= np.array([info["achievements"][k] > 0 for k in names])
            alive[i] = not done
        if not alive.any() and not fresh.any():
            break
    reps = args.imag_samples
    start = {k: v.repeat_interleave(reps, 0) for k, v in start.items()}
    J_hat = imagined_return(wm, behavior.actor, start, T)
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(1)
    onestep_kl, reward_err, dv = cat(onestep_kl), cat(reward_err), cat(dv)
    rates = unlocked.mean(0)
    row = {
        "d": float(np.sqrt(kl_sum.mean())),
        "kl_per_step": float(kl_sum.sum() / max(length.sum(), 1)),
        "J": float(J.mean()), "J_sd": float(J.std()),
        "J_hat": float(J_hat.mean()), "J_hat_sd": float(J_hat.std()),
        "crafter_score": crafter_score(rates),
        "ep_len": float(length.mean()),
        "onestep_kl_mean": float(onestep_kl.mean()),
        "onestep_kl_p95": float(np.percentile(onestep_kl, 95)),
        "reward_err": float(reward_err.mean()),
        "dv_abs": float(np.abs(dv).mean()),
        "dv_signed": float(dv.mean()),
    }
    return row, dict(zip(names, rates.tolist()))


# ----------------------------------------------------------------------------
# Step 6: plot (same style as frozenLake.py)
# ----------------------------------------------------------------------------
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def read_curve(run):
    with (pathlib.Path(run) / "curve.csv").open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def plot(runs, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.patch.set_facecolor(SURFACE)
    for i, run in enumerate(runs):
        c, color, name = read_curve(run), SERIES[i % len(SERIES)], pathlib.Path(run).name
        ax.fill_between(c["d"], c["J"] - c["J_sd"], c["J"] + c["J_sd"], color=color, alpha=0.12, lw=0)
        ax.plot(c["d"], c["J"], color=color, lw=2, marker="o", ms=3, label=f"Real J, {name}")
        ax.plot(c["d"], c["J_hat"], color=color, lw=2, ls="--", label=f"Imagined Ĵ, {name}")
        peak = c["J"].argmax()
        ax.plot(c["d"][peak], c["J"][peak], "o", ms=8, color=color, mec=SURFACE, mew=2, zorder=5)
        ax.annotate(f"d* = {c['d'][peak]:.2f}", (c["d"][peak], c["J"][peak]),
                    textcoords="offset points", xytext=(6, -16), fontsize=9, color=INK)
    ax.set_xlabel("Optimization pressure d = √KL(π ‖ π₀) on real trajectories", color=INK, fontsize=10)
    ax.set_ylabel("Undiscounted return over T steps", color=INK, fontsize=10)
    ax.set_title("Crafter, frozen world model: real vs imagined return\n"
                 "(band = ±1 sd of J across eval episodes)", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved plot to {path}")


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
SMOKE = dict(n=1500, heldout=300, wm_updates=50, bc_updates=50, ac_updates=40,
             critic_warmup=10, eval_every=20, eval_episodes=2, T=100, imag_samples=2,
             wm_log_every=25, heldout_batches=2)


def parse_args():
    p = argparse.ArgumentParser(description="Frozen world model, imagination-only training")
    p.add_argument("--data", help="folder of episode .npz files (part (a) train_eps)")
    p.add_argument("--out", help="run folder")
    p.add_argument("--wm_dir", help="where wm.pt / pi0.pt are cached (default: --out)")
    p.add_argument("--size", default="size_s")
    p.add_argument("--extra", nargs="*", default=["burst"], help="more config blocks")
    p.add_argument("--n", type=int, default=150_000, help="training transitions")
    p.add_argument("--heldout", type=int, default=50_000, help="held-out transitions")
    p.add_argument("--data_seed", type=int, default=0, help="episode shuffle / held-out split")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wm_updates", type=int, default=20_000)
    p.add_argument("--bc_updates", type=int, default=5_000)
    p.add_argument("--bc_lr", type=float, default=3e-4)
    p.add_argument("--horizon", type=int, default=15, help="imagination horizon H")
    p.add_argument("--kl_coef", type=float, default=0.0, help="KL(pi || pi_0) penalty")
    p.add_argument("--ac_updates", type=int, default=40_000)
    p.add_argument("--critic_warmup", type=int, default=1_000, help="critic-only updates first")
    p.add_argument("--eval_every", type=int, default=2_000)
    p.add_argument("--eval_episodes", type=int, default=16)
    p.add_argument("--eval_seed", type=int, default=10_000, help="same worlds at every checkpoint")
    p.add_argument("--eval_sample", type=int, default=1, help="1: sample actions, 0: argmax")
    p.add_argument("--T", type=int, default=1000, help="eval episode cap (steps)")
    p.add_argument("--imag_samples", type=int, default=4, help="imagined rollouts per episode")
    p.add_argument("--wm_log_every", type=int, default=1_000)
    p.add_argument("--heldout_batches", type=int, default=8)
    p.add_argument("--smoke", action="store_true", help="tiny settings to test the pipeline")
    p.add_argument("--stop_after_bc", action="store_true",
                   help="only train and cache wm.pt / pi0.pt in --wm_dir (one job per N; seed jobs then share them)")
    p.add_argument("--plot", nargs="+", metavar="RUN", help="only plot these run folders")
    args, remaining = p.parse_known_args()
    if args.smoke:
        for k, v in SMOKE.items():
            setattr(args, k, v)
        args.extra = [e for e in args.extra if e != "burst"] + ["smoke"]
    return args, remaining


def main():
    args, remaining = parse_args()
    if args.plot:
        plot(args.plot, pathlib.Path(args.plot[0]) / "curve.png")
        return
    if not (args.data and args.out):
        raise SystemExit("pass --data and --out")
    out = pathlib.Path(args.out)
    wm_dir = pathlib.Path(args.wm_dir or args.out)
    out.mkdir(parents=True, exist_ok=True)
    wm_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(["crafter", "crafter_ours", args.size, *args.extra],
                         ["--imag_horizon", str(args.horizon), "--seed", str(args.seed), *remaining])
    config.num_actions = 17
    tools.set_seed_everywhere(args.seed)
    (out / "args.json").write_text(json.dumps(
        {"args": vars(args), "config": {k: str(v) for k, v in vars(config).items()}}, indent=1))
    log_file = (out / "log.jsonl").open("a")

    def log(row):
        row = {"time": round(time.time(), 1), **row}
        log_file.write(json.dumps(row) + "\n")
        log_file.flush()
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
              flush=True)

    # 1. data
    train_files, held_files = split_episodes(args.data, args.n, args.heldout, args.data_seed)
    train_eps, held_eps = load_episodes(train_files), load_episodes(held_files)
    count = lambda eps: sum(len(e["reward"]) - 1 for e in eps.values())
    log({"stage": "data", "train_episodes": len(train_eps), "train_transitions": count(train_eps),
         "heldout_episodes": len(held_eps), "heldout_transitions": count(held_eps)})
    train_it = batches(train_eps, config, seed=args.seed)
    held_it = batches(held_eps, config, seed=10_000 + args.data_seed)

    # 2. world model
    env = make_crafter_env(config, seed=0)
    wm = models.WorldModel(env.observation_space, env.action_space, 0, config).to(config.device)
    wm.requires_grad_(False)
    wm_path = wm_dir / "wm.pt"
    if wm_path.exists():
        wm.load_state_dict(torch.load(wm_path, map_location=config.device))
        log({"stage": "wm", "loaded": str(wm_path)})
    else:
        train_world_model(wm, train_it, held_it, config, args, log)
        torch.save(wm.state_dict(), wm_path)
    freeze(wm)
    del wm._model_opt  # frozen: nothing may step it

    # 3. pi_0
    behavior = FrozenWMBehavior(config, wm, args.kl_coef).to(config.device)
    behavior.requires_grad_(False)
    pi0_path = wm_dir / "pi0.pt"
    if pi0_path.exists():
        behavior.actor.load_state_dict(torch.load(pi0_path, map_location=config.device))
        log({"stage": "bc", "loaded": str(pi0_path)})
    else:
        train_bc(wm, behavior.actor, train_it, held_it, args, log)
        torch.save(behavior.actor.state_dict(), pi0_path)
    behavior.set_reference(copy.deepcopy(behavior.actor))
    if args.stop_after_bc:
        return

    # 4-5. imagination-only actor-critic with periodic real evaluation
    reward_fn = lambda f, s, a: wm.heads["reward"](wm.dynamics.get_feat(s)).mode()
    actor_lr = [g["lr"] for g in behavior._actor_opt._opt.param_groups]
    ac_path, resumed = out / "latest_ac.pt", None
    if ac_path.exists():  # burst instances can be shut down mid-run: continue from the last checkpoint
        ck = torch.load(ac_path, map_location=config.device)
        missing, unexpected = behavior.load_state_dict(ck["behavior"], strict=False)
        if unexpected or any(not k.startswith("_world_model.") for k in missing):
            raise RuntimeError(f"latest_ac.pt does not match: missing {missing}, unexpected {unexpected}")
        behavior._actor_opt._opt.load_state_dict(ck["actor_opt"])
        behavior._value_opt._opt.load_state_dict(ck["value_opt"])
        behavior._updates, resumed = ck["slow_updates"], ck["update"]
        log({"stage": "ac", "resumed_at_update": resumed})
    curve_path = out / "curve.csv"
    mode = "a" if resumed is not None else "w"
    curve_file = curve_path.open(mode, newline="")
    writer = csv.DictWriter(curve_file, fieldnames=next(csv.reader(curve_path.open()))) if resumed is not None else None
    evals_file = (out / "evals.jsonl").open(mode)
    recent, start = [], time.time()
    total = args.critic_warmup + args.ac_updates
    for update in range(resumed or 0, total + 1):
        actor_updates = max(0, update - args.critic_warmup)
        if update >= args.critic_warmup and actor_updates % args.eval_every == 0 and update != resumed:
            row, rates = evaluate(wm, behavior, config, args)
            imag = mean_dicts(recent) if recent else {}
            row = {"updates": actor_updates, **row,
                   "imag_kl_pi0": imag.get("imag_kl_pi0", 0.0),
                   "actor_entropy": imag.get("actor_entropy", float("nan")),
                   "imag_reward": imag.get("imag_reward_mean", float("nan")),
                   "wall_s": round(time.time() - start, 1)}
            recent = []
            if writer is None:
                writer = csv.DictWriter(curve_file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            curve_file.flush()
            evals_file.write(json.dumps({"updates": actor_updates, "success": rates}) + "\n")
            evals_file.flush()
            log({"stage": "eval", **row})
            # `update` = training steps done so far; the frozen world model is not saved again (it is in wm_dir)
            state = {k: v for k, v in behavior.state_dict().items() if not k.startswith("_world_model.")}
            torch.save({"behavior": state, "actor_opt": behavior._actor_opt._opt.state_dict(),
                        "value_opt": behavior._value_opt._opt.state_dict(),
                        "slow_updates": getattr(behavior, "_updates", 0), "update": update}, ac_path.with_suffix(".tmp"))
            ac_path.with_suffix(".tmp").replace(ac_path)  # atomic, so a shutdown mid-save leaves the old checkpoint
        if update == total:
            break
        warm = update < args.critic_warmup
        for g, lr in zip(behavior._actor_opt._opt.param_groups, actor_lr):
            g["lr"] = 0.0 if warm else lr  # actor held at pi_0 during warmup
        start_states = dataset_starts(wm, next(train_it))
        mets = behavior._train(start_states, reward_fn)[-1]
        recent.append({k: float(mets[k]) for k in
                       ("imag_kl_pi0", "actor_entropy", "imag_reward_mean", "value_mean")})
    curve_file.close()
    evals_file.close()
    plot([out], out / "curve.png")


if __name__ == "__main__":
    main()
