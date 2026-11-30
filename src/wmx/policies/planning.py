"""Sampling-based planning in a frozen model: CEM (Rubinstein 1999; PETS) and MPPI (TD-MPC2).

d for planning (docs/METRICS.md): the executed policy at state s is the planner's first-step Gaussian
N(mu(s), std(s)) over pre-tanh actions, so the per-state KL to pi0 is the closed-form Gaussian KL
KL(N(mu, std) || pi0(.|s)), summed over the trajectory like any other policy. The optimization-pressure axis is the
number of planner iterations: 0 iterations returns pi0(.|s) exactly, so d = 0.

That axis is coarse: one CEM iteration already moves d from 0 to ~14 at the default settings. The alternative axis
(plan_axis: alpha) fixes the iterations and moves the executed first-step Gaussian a fraction alpha of the way from
pi0(.|s) to the planner's: mean mu0 + alpha (mu - mu0), log-std log std0 + alpha (log std - log std0). Per dimension,
KL(alpha) = -alpha c + (exp(2 alpha c) + alpha^2 m^2) / 2 - 1/2 with c = log(std/std0), m = (mu - mu0) / std0, whose
derivative c (exp(2 alpha c) - 1) + alpha m^2 is >= 0: pressure grows monotonically from 0 (alpha = 0, pi0 exactly) to
the full planner (alpha = 1), continuously, so d is resolved near 0.
"""
from collections.abc import Callable

import torch
from torch.distributions import Independent, Normal

from wmx.policies.actor_critic import GaussianActor
from wmx.utils import guard_step


@torch.no_grad()
def plan_return(model, s: torch.Tensor, u: torch.Tensor, gamma: float,
                terminal: Callable[[torch.Tensor], torch.Tensor] | None) -> torch.Tensor:
    """Model return of open-loop pre-tanh sequences u (B, P, H, A) from s (B, S):
    sum_t gamma^t (prod_{k<t} c_k) r_t [+ gamma^H prod c terminal(s_H)]. Returns (B, P)."""
    B, P, H, A = u.shape
    x = s[:, None].expand(B, P, s.shape[-1]).reshape(B * P, -1)
    ret, disc = torch.zeros(B * P, device=s.device), torch.ones(B * P, device=s.device)
    for t in range(H):
        x, r, c = model.step(x, torch.tanh(u[:, :, t].reshape(B * P, A)))
        x, r, c, _ = guard_step(model, x, r, c)   # a diverged sample scores 0 from there on, never NaN in topk
        ret, disc = ret + disc * r, disc * gamma * c
    if terminal is not None:
        ret = ret + disc * terminal(x)
    return ret.view(B, P)


@torch.no_grad()
def plan(model, pi0: GaussianActor, s: torch.Tensor, H: int, gamma: float, iters: int, pop: int, elites: int,
         temperature: float, terminal: Callable[[torch.Tensor], torch.Tensor] | None, alpha: float = 1.0) -> Independent:
    """First-step action distribution after `iters` CEM/MPPI iterations from s (B, S).
    Init: mean/std of pi0 along pi0's mean imagined trajectory. Each iteration samples `pop` sequences, keeps the top
    `elites` by plan_return and refits mean/std with weights softmax(temperature * R_elite) (temperature = 0: CEM,
    equal weights; > 0: MPPI). std is floored at pi0.min_std so KL to pi0 stays finite. alpha in [0, 1]: the
    returned Gaussian is moved only a fraction alpha from pi0(.|s) toward the planner's (module docstring)."""
    if alpha == 0 or iters == 0:
        return pi0(s)                                                         # exactly pi0: d = 0, no planning cost
    mus, stds, x = [], [], s
    for _ in range(H):
        d = pi0(x).base_dist
        mus.append(d.loc), stds.append(d.scale)
        x = model.step(x, torch.tanh(d.loc))[0]
    mu, std = torch.stack(mus, 1), torch.stack(stds, 1)                       # (B, H, A)
    for _ in range(iters):
        u = mu[:, None] + std[:, None] * torch.randn(len(s), pop, *mu.shape[1:], device=s.device)  # (B, P, H, A)
        top = plan_return(model, s, u, gamma, terminal).topk(elites, -1)
        w = (temperature * top.values).softmax(-1)[..., None, None]           # (B, E, 1, 1)
        ue = u.gather(1, top.indices[..., None, None].expand(-1, -1, *mu.shape[1:]))
        mu = (w * ue).sum(1)
        std = (w * (ue - mu[:, None]) ** 2).sum(1).sqrt().clamp(min=pi0.min_std)
    if alpha == 1:
        return Independent(Normal(mu[:, 0], std[:, 0]), 1)
    mu0, std0 = mus[0], stds[0]                                               # pi0(.|s), the init's first step
    mu1 = mu0 + alpha * (mu[:, 0] - mu0)
    std1 = (std0.log() + alpha * (std[:, 0].log() - std0.log())).exp()        # between two stds >= min_std ...
    return Independent(Normal(mu1, std1.clamp(min=pi0.min_std)), 1)          # ... up to float round-off
