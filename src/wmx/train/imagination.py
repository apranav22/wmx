"""Generic per-run pipeline (CONTEXT.md §4) for learned world models with the frozen-model interface
(docs/ARCHITECTURE.md): model training + BC (cached), evaluation in imagination and in the real env, and the two
optimizers (imagination actor-critic, CEM/MPPI planning). train/crafter.py and train/vector.py build the pieces.

`cfg` is a CrafterConfig or VectorConfig; only the fields shared by both are read here.
"""
import copy
import hashlib
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import Distribution, kl_divergence

from wmx.data.replay import SequenceSampler
from wmx.metrics import d_from_kl
from wmx.policies.actor_critic import Actor, ImaginationAC
from wmx.utils import checksum, file_lock, guard_step

Policy = Callable[[torch.Tensor], Distribution]
STATE_FILE = "ac_state.pt"   # resume state of an unfinished optimization (removed when the run finishes)


def fit_model(model, sampler: SequenceSampler, cfg, rng: np.random.Generator, device: torch.device) -> None:
    """cfg.wm_steps Adam steps on model.loss(batch), gradient norm clipped at cfg.grad_clip."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg.wm_lr, eps=1e-8)
    for step in range(cfg.wm_steps):
        loss, logs = model.loss(sampler.sample(cfg.batch, rng, device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if step % 1000 == 0:
            print(f"wm {step}", {k: round(v, 3) for k, v in logs.items()}, flush=True)


def behavior_cloning(model, actor: Actor, sampler: SequenceSampler, cfg, rng: np.random.Generator,
                     device: torch.device) -> None:
    """pi0: maximize log pi(a_t | s_t) on the frozen model's filtered states s_t of the data."""
    opt = torch.optim.Adam(actor.parameters(), lr=cfg.bc_lr, eps=1e-5)
    for _ in range(cfg.bc_steps):
        batch = sampler.sample(cfg.batch, rng, device)
        with torch.no_grad():
            s = model.filter(batch)
        loss = -actor.log_prob_data(s, batch["action"].flatten(0, 1), getattr(cfg, "bc_action_eps", None)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def load_or_train(cfg, fields: tuple[str, ...], model, pi0: Actor, sampler: SequenceSampler,
                  rng: np.random.Generator, device: torch.device):
    """Model + pi0, cached on disk keyed by `fields` so runs differing only in the optimizer settings share them.
    Returns both frozen (requires_grad False, eval mode)."""
    key = hashlib.sha1(repr([getattr(cfg, k) for k in fields]).encode()).hexdigest()[:10]
    path = Path(cfg.model_cache_dir) / f"N={cfg.N}_seed={cfg.seed}_{key}.pt"
    with file_lock(path):
        # One run trains the model; concurrent runs with the same key wait here, then load it.
        # Prefer `sweep.py --group` so runs sharing a model never wait on each other.
        if path.exists():
            state = torch.load(path, map_location=device)
            model.load_state_dict(state["model"])
            pi0.load_state_dict(state["pi0"])
        else:
            fit_model(model, sampler, cfg, rng, device)
            behavior_cloning(model, pi0, sampler, cfg, rng, device)
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            torch.save({"model": model.state_dict(), "pi0": pi0.state_dict()}, tmp)
            os.replace(tmp, path)  # atomic: a reader never sees a partial file
    return model.requires_grad_(False).eval(), pi0.requires_grad_(False).eval()


@torch.no_grad()
def evaluate_imag(model, policy: Policy, pi0: Actor, obs0: torch.Tensor, length: int) -> dict[str, float | None]:
    """Imagined episodes from real first observations obs0 (n, ...). w_t = prod_{k<=t} c_k is the model's probability
    that state t is alive (w_0 = 1). Return = sum_t w_t r_{t+1}; KL sum = sum_t w_t KL(pi||pi0)(s_t).
    ensemble_disagreement = w-weighted mean of model.disagreement over the imagined states (ensembles only).
    imag_diverged = fraction of episodes ended by a diverged state (utils.guard_step), which counts as termination."""
    n, device = len(obs0), obs0.device
    s = model.observe_step(model.init_state(n, device), torch.zeros(n, model.act_dim, device=device), obs0,
                           torch.ones(n, device=device))[0]
    w, ret, kl_sum = torch.ones(n, device=device), torch.zeros(n, device=device), torch.zeros(n, device=device)
    w_sum, dis, has_dis = 0.0, 0.0, hasattr(model, "disagreement")
    diverged = torch.zeros(n, dtype=torch.bool, device=device)
    for _ in range(length):
        p = policy(s)
        kl_sum += w * kl_divergence(p, pi0(s))
        w_sum += w.sum().item()
        v = pi0.to_vec(p.sample())
        if has_dis:
            dis += (w * model.disagreement(s, v)).sum().item()
        s, r, c = model.step(s, v)
        s, r, c, bad = guard_step(model, s, r, c)
        diverged |= bad & (w > 0)
        ret += w * r
        w = w * c
        if w.max() < 1e-4:
            break
    return dict(imagined_return=ret.mean().item(), imagined_return_se=(ret.std() / n**0.5).item(),
                d_imag=d_from_kl(kl_sum), kl_step_imag=kl_sum.sum().item() / w_sum,
                ensemble_disagreement=dis / w_sum if has_dis else None, imag_diverged=diverged.float().mean().item())


@torch.no_grad()
def evaluate_real(model, policy: Policy, pi0: Actor, make_env: Callable, seeds: list[int], qs: list[float],
                  device: torch.device, probe=None) -> dict[str, float]:
    """len(seeds) real episodes in lockstep; the policy acts on filtered model states. Also measures the delta proxy
    and |r_hat - r| on the policy's own real states (t >= 1). With a probe (models.probe.ObsProbe, vector obs),
    delta_q* is the probe's one-step obs error, comparable across architectures, and the architecture's own proxy
    (model.observe_step) is kept as delta_native_q*; without one (Crafter), delta_q* is the native proxy."""
    envs = [make_env(s) for s in seeds]
    n = len(envs)
    obs = np.stack([e.reset() for e in envs])
    s, prev = model.init_state(n, device), torch.zeros(n, model.act_dim, device=device)
    first, alive, ret, last_r = torch.ones(n, device=device), np.ones(n, bool), np.zeros(n), np.zeros(n)
    kl_sum, n_steps, errs, rerrs, perrs = torch.zeros(n, device=device), 0, [], [], []
    while alive.any():
        o = torch.as_tensor(obs, device=device)
        if probe is not None and first[0] == 0:
            perr = probe.step_error(model, s, prev, o)                        # s, prev: state and action at t - 1
        s, err, r_hat = model.observe_step(s, prev, o, first)
        live = torch.as_tensor(alive, device=device)
        if first[0] == 0:
            errs.append(err[live])
            if probe is not None:
                perrs.append(perr[live])
            rerrs.append((r_hat - torch.as_tensor(last_r, device=device, dtype=r_hat.dtype)).abs()[live])
        p = policy(s)
        kl_sum += live * kl_divergence(p, pi0(s))
        n_steps += int(alive.sum())
        a = p.sample()
        prev, a_env = pi0.to_vec(a), pi0.to_env(a).cpu().numpy()
        for i in np.flatnonzero(alive):
            obs[i], last_r[i], _, done = envs[i].step(a_env[i])
            ret[i] += last_r[i]
            alive[i] = not done
        first = torch.zeros(n, device=device)
    real_steps = sum(e.steps for e in envs)
    if real_steps == 0:
        raise RuntimeError("evaluation did not step the real environment")
    quant = lambda e: torch.quantile(torch.cat(e).float().cpu(), torch.tensor(qs))
    if probe is None:
        deltas = {f"delta_q{q_}": v.item() for q_, v in zip(qs, quant(errs))}
    else:
        deltas = {f"delta_q{q_}": v.item() for q_, v in zip(qs, quant(perrs))}
        deltas |= {f"delta_native_q{q_}": v.item() for q_, v in zip(qs, quant(errs))}
    return dict(true_return=ret.mean(), true_return_se=ret.std() / n**0.5, d_real=d_from_kl(kl_sum),
                kl_step_real=kl_sum.sum().item() / n_steps, reward_error=torch.cat(rerrs).mean().item(),
                real_env_steps=real_steps, **deltas)


def checkpoint(cfg, step: int, model, policy: Policy, pi0: Actor, obs0: torch.Tensor, make_env: Callable,
               rng: np.random.Generator, device: torch.device, info: dict, probe=None) -> dict:
    """One metrics row (CONTEXT.md §4 schema + info columns)."""
    seeds = [int(s) for s in rng.integers(2**31, size=cfg.eval_episodes)]
    return dict(seed=cfg.seed, step=step, **info, **evaluate_imag(model, policy, pi0, obs0, cfg.episode_length),
                **evaluate_real(model, policy, pi0, make_env, seeds, cfg.delta_quantiles, device, probe))


def finish(run_dir: Path, rows: list[dict], model, pi0: Actor, frozen: str) -> pd.DataFrame:
    if checksum(*model.parameters(), *pi0.parameters()) != frozen:
        raise RuntimeError("frozen world model or pi0 changed during policy optimization")
    (run_dir / "done").touch()
    (run_dir / STATE_FILE).unlink(missing_ok=True)
    return pd.DataFrame(rows)


def save_state(run_dir: Path, **state) -> None:
    """Atomic: a requeued job never reads a half-written file."""
    tmp = run_dir / f"{STATE_FILE}.tmp{os.getpid()}"
    torch.save(state, tmp)
    os.replace(tmp, run_dir / STATE_FILE)


def rng_state(rng: np.random.Generator) -> dict:
    return dict(numpy=rng.bit_generator.state, torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(rng: np.random.Generator, st: dict) -> None:
    rng.bit_generator.state = st["numpy"]
    torch.set_rng_state(st["torch"])
    if st["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def run_ac(cfg, run_dir: Path, model, pi0: Actor, sampler: SequenceSampler, obs0: torch.Tensor, make_env: Callable,
           rng: np.random.Generator, device: torch.device, info: dict, hidden: int, mopo: float,
           probe=None) -> pd.DataFrame:
    """pi <- pi0 (identical weights, so d = 0 at step 0), then actor-critic in imagination only, far past the usual
    stopping point; one row per checkpoint, written as we go. Resumable: at every checkpoint the actor, critic,
    optimizers, return scale, rows and RNG states go to run_dir/ac_state.pt; a restarted run (e.g. a requeued SLURM
    job) continues from the last checkpoint instead of from step 0."""
    frozen = checksum(*model.parameters(), *pi0.parameters())
    pi = copy.deepcopy(pi0).requires_grad_(True).train()
    ac = ImaginationAC(model, pi, hidden, cfg.gamma, cfg.lam, cfg.entropy, cfg.actor_lr, cfg.critic_lr, cfg.slow_decay,
                       cfg.grad_clip, mopo)
    rows, logs, start = [], {}, 0
    early = {cfg.critic_warmup + s for s in getattr(cfg, "early_checkpoints", ())}   # counted from when the actor starts moving; Crafter has none
    if (run_dir / STATE_FILE).exists():
        st = torch.load(run_dir / STATE_FILE, map_location=device, weights_only=False)
        pi.load_state_dict(st["pi"])
        ac.load_state_dict(st["ac"])
        set_rng_state(rng, st["rng"])
        rows, logs, start = st["rows"], st["logs"], st["step"]
        print(f"resumed at step {start} ({len(rows)} checkpoints)", flush=True)
    for step in range(start, cfg.ac_steps + 1):
        if (step % cfg.every == 0 or step == cfg.ac_steps or step in early) and not (rows and rows[-1]["step"] == step):
            rows.append(checkpoint(cfg, step, model, pi, pi0, obs0, make_env, rng, device, info | logs, probe))
            pd.DataFrame(rows).to_csv(run_dir / "metrics.csv", index=False)
            print(f"step {step}", {k: rows[-1][k] for k in ("imagined_return", "true_return", "d_imag", "d_real")},
                  flush=True)
            save_state(run_dir, step=step, rows=rows, logs=logs, pi=pi.state_dict(), ac=ac.state_dict(),
                       rng=rng_state(rng))
        if step == cfg.ac_steps:
            break
        batch = sampler.sample(cfg.batch, rng, device)
        with torch.no_grad():
            s = model.filter(batch)
        logs = ac.update(s, batch["cont"].flatten(), cfg.H, train_actor=step >= cfg.critic_warmup)
    return finish(run_dir, rows, model, pi0, frozen)
