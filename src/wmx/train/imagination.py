"""Setting D pipeline pieces (Crafter, Dreamer-style RSSM): model training + behaviour cloning (cached), evaluation in
imagination (prior dynamics) and in the real env (frozen encoder + posterior filtering of real observation histories),
imagination actor-critic. Both evaluations start from the SAME fixed set of real initial observations (eval seeds),
so per-episode returns are paired across checkpoints and dynamics.
"""
import copy
import hashlib
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import kl_divergence

from wmx.data.replay import SequenceSampler
from wmx.exact import add_curve_metrics
from wmx.models.rssm import obs_target
from wmx.policies.actor_critic import Actor, ImaginationAC
from wmx.utils import checksum, file_lock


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
        loss = -actor.log_prob_data(s, batch["action"].flatten(0, 1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def load_or_train(cfg, fields: tuple[str, ...], model, pi0: Actor, sampler: SequenceSampler,
                  rng: np.random.Generator, device: torch.device):
    """Model + pi0, cached on disk keyed by `fields` so runs differing only in H or actor-critic settings share them.
    Returns both frozen (requires_grad False, eval mode)."""
    key = hashlib.sha1(repr([getattr(cfg, k) for k in fields]).encode()).hexdigest()[:10]
    path = Path(cfg.model_cache_dir) / f"N={cfg.N}_seed={cfg.seed}_{key}.pt"
    with file_lock(path):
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
def validate(model, sampler: SequenceSampler, cfg, rng: np.random.Generator, device: torch.device,
             batches: int = 10) -> dict[str, float]:
    """World-model loss terms on held-out episodes (never in the training budget), averaged over batches."""
    logs = [model.loss(sampler.sample(cfg.batch, rng, device))[1] for _ in range(batches)]
    return {f"val_{k}": float(np.mean([l[k] for l in logs])) for k in logs[0]}


@torch.no_grad()
def evaluate_imag(model, policy, pi0: Actor, obs0: torch.Tensor, length: int) -> dict:
    """Imagined episodes (prior dynamics) from the real first observations obs0 (n, ...). w_t = prod_{k<=t} c_k is the
    model's probability that step t is alive. Return = sum_t w_t r_{t+1}; KL sum = sum_t w_t KL(pi||pi0)(s_t)."""
    n, device = len(obs0), obs0.device
    s = model.observe_step(model.init_state(n, device), torch.zeros(n, model.act_dim, device=device), obs0,
                           torch.ones(n, device=device))[0]
    w, ret, kl = torch.ones(n, device=device), torch.zeros(n, device=device), torch.zeros(n, device=device)
    for _ in range(length):
        p = policy(s)
        kl += w * kl_divergence(p, pi0(s))
        s, r, c = model.step(s, pi0.to_vec(p.sample()))
        ret += w * r
        w = w * c
        if w.max() < 1e-4:
            break
    return dict(ret=ret.cpu().numpy(), kl=kl.cpu().numpy())


@torch.no_grad()
def evaluate_real(model, policy, pi0: Actor, envs: list, qs: list[float], device: torch.device) -> dict:
    """Real episodes in lockstep; the policy acts on posterior-filtered model states of the real history. D5
    diagnostics on the policy's own real steps (t >= 1): latent shift TV(prior, posterior) quantiles, signed and
    absolute reward error (all steps and achievement-unlock steps r >= 0.9), reconstruction MSE, continuation error."""
    n = len(envs)
    obs = np.stack([e.reset() for e in envs])
    s, prev = model.init_state(n, device), torch.zeros(n, model.act_dim, device=device)
    first, alive, ret = torch.ones(n, device=device), np.ones(n, bool), np.zeros(n)
    last_r, last_term, kl = np.zeros(n), np.zeros(n), torch.zeros(n, device=device)
    D = {k: [] for k in ("tv", "rerr", "unlock", "recon", "cerr")}
    while alive.any():
        o = torch.as_tensor(obs, device=device)
        s, tv, r_hat = model.observe_step(s, prev, o, first)
        live = torch.as_tensor(alive, device=device)
        if first[0] == 0:
            r_t = torch.as_tensor(last_r, device=device, dtype=r_hat.dtype)
            D["tv"].append(tv[live])
            D["rerr"].append((r_hat - r_t)[live])
            D["unlock"].append((r_hat - r_t)[live & (r_t >= 0.9)])
            D["recon"].append(((model.decoder(s) - obs_target(o)) ** 2).flatten(1).mean(1)[live])
            D["cerr"].append((model.cont(s) - (1 - torch.as_tensor(last_term, device=device)))[live])
        p = policy(s)
        kl += live * kl_divergence(p, pi0(s))
        a = p.sample()
        prev, a_env = pi0.to_vec(a), pi0.to_env(a).cpu().numpy()
        for i in np.flatnonzero(alive):
            obs[i], last_r[i], last_term[i], done = envs[i].step(a_env[i])
            ret[i] += last_r[i]
            alive[i] = not done
        first = torch.zeros(n, device=device)
    steps = sum(e.steps for e in envs)
    if steps == 0:
        raise RuntimeError("evaluation did not step the real environment")
    D = {k: torch.cat(v).float().cpu() if v else torch.zeros(0) for k, v in D.items()}
    q = torch.quantile(D["tv"], torch.tensor(qs)) if len(D["tv"]) else torch.full((len(qs),), float("nan"))
    nan = lambda x, f: f(x).item() if len(x) else float("nan")
    return dict(ret=ret, kl=kl.cpu().numpy(), real_env_steps=steps,
                achievements=float(np.mean([e.achievements for e in envs])),
                reward_bias=nan(D["rerr"], torch.mean), reward_error=nan(D["rerr"], lambda x: x.abs().mean()),
                reward_bias_unlock=nan(D["unlock"], torch.mean), unlock_steps=len(D["unlock"]),
                recon_mse=nan(D["recon"], torch.mean), cont_bias=nan(D["cerr"], torch.mean),
                **{f"delta_q{q_}": v.item() for q_, v in zip(qs, q)})


def run_ac(cfg, run_dir: Path, model, pi0: Actor, sampler: SequenceSampler, make_env: Callable, eval_seeds: list[int],
           device: torch.device, info: dict, hidden: int) -> pd.DataFrame:
    """pi <- pi0 (identical weights, so d = 0 at step 0), then actor-critic in imagination only; every checkpoint is
    evaluated in the real env and in imagination from the same fixed initial observations."""
    frozen = checksum(*model.parameters(), *pi0.parameters())
    obs0 = torch.as_tensor(np.stack([make_env(s).reset() for s in eval_seeds]), device=device)
    pi = copy.deepcopy(pi0).requires_grad_(True).train()
    ac = ImaginationAC(model, pi, hidden, cfg.gamma, cfg.lam, cfg.entropy, cfg.actor_lr, cfg.critic_lr, cfg.slow_decay,
                       cfg.grad_clip)
    rng, rows, raw, logs = np.random.default_rng([cfg.seed, 2]), [], [], {}
    n = len(eval_seeds)
    # Resume: the actor-critic state is saved after every evaluation point to run_dir/ac_state.pt (atomic write) and
    # restored here, RNG streams included, so a killed run continues from its last checkpoint instead of step 0.
    # The file is kept after `done`: it holds the final policy, critic and optimizer state.
    ckpt, start = run_dir / "ac_state.pt", 0
    resumed = ckpt.exists()
    if resumed:
        st = torch.load(ckpt, map_location=device, weights_only=False)
        pi.load_state_dict(st["pi"])
        ac.critic.load_state_dict(st["critic"])
        ac.slow.load_state_dict(st["slow"])
        ac.opt_a.load_state_dict(st["opt_a"])
        ac.opt_c.load_state_dict(st["opt_c"])
        ac.scale, rng.bit_generator.state = st["scale"], st["np_rng"]
        torch.set_rng_state(st["torch_rng"])
        if st["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        rows, raw, logs, start = st["rows"], st["raw"], st["logs"], st["step"]
        print(f"resume from step {start} ({len(rows)} checkpoints)", flush=True)
    for step in range(start, cfg.ac_steps + 1):
        if (step % cfg.every == 0 or step == cfg.ac_steps) and not (resumed and step == start):  # evaluated before the save
            im = evaluate_imag(model, pi, pi0, obs0, cfg.episode_length)
            re = evaluate_real(model, pi, pi0, [make_env(s) for s in eval_seeds], cfg.delta_quantiles, device)
            rows.append(dict(update=step, grad_updates=step, synthetic_transitions=step * cfg.batch * cfg.seq_len * cfg.H,
                             J_true=re["ret"].mean(), J_true_se=re["ret"].std() / n**0.5,
                             J_model=im["ret"].mean(), J_model_se=im["ret"].std() / n**0.5,
                             d_true=float(np.sqrt(re["kl"].mean())), d_model=float(np.sqrt(im["kl"].mean())),
                             **{k: v for k, v in re.items() if k not in ("ret", "kl")}, **info, **logs))
            raw.append(np.stack([re["ret"], im["ret"], re["kl"], im["kl"]]))
            pd.DataFrame(rows).to_csv(run_dir / "metrics.csv", index=False)
            print(f"step {step}", {k: rows[-1][k] for k in ("J_model", "J_true", "d_model", "d_true")}, flush=True)
            tmp = ckpt.with_suffix(f".tmp{os.getpid()}")
            torch.save(dict(step=step, rows=rows, raw=raw, logs=logs, pi=pi.state_dict(), critic=ac.critic.state_dict(),
                            slow=ac.slow.state_dict(), opt_a=ac.opt_a.state_dict(), opt_c=ac.opt_c.state_dict(),
                            scale=ac.scale, np_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None), tmp)
            os.replace(tmp, ckpt)
        if step == cfg.ac_steps:
            break
        batch = sampler.sample(cfg.batch, rng, device)
        with torch.no_grad():
            s = model.filter(batch)
        logs = ac.update(s, batch["cont"].flatten(), cfg.H, train_actor=step >= cfg.critic_warmup)
    if checksum(*model.parameters(), *pi0.parameters()) != frozen:
        raise RuntimeError("frozen world model or pi0 changed during policy optimization")
    df = add_curve_metrics(pd.DataFrame(rows))
    df.to_csv(run_dir / "metrics.csv", index=False)
    np.savez_compressed(run_dir / "evals.npz", raw=np.stack(raw), updates=df["update"].to_numpy(),
                        rows=np.array(["ret_true", "ret_model", "kl_true", "kl_model"]))
    (run_dir / "done").touch()
    return df
