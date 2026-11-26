"""Shared observation probe: makes one-step error comparable across world-model architectures (vector obs only).

Each architecture's native one-step error lives in a different space: the ensemble predicts observations directly,
the RSSM decodes through its own decoder, TD-MPC2 through a 1-layer probe trained alongside it, and the delta proxies
are three different quantities (normalized RMS obs error, categorical TV between prior and posterior, latent RMS).
Here every frozen model gets the SAME probe, fitted after the model is frozen and never shaping it: an MLP of fixed
capacity from the model's deterministic one-step prediction model.predict(s_{t-1}, a_{t-1}) to the normalized
observation o_t. Its error is in normalized obs units for every architecture:
  holdout_error   mean over held-out windows of mean_dims ((probe(pred) - norm(o_t))^2)
  delta_q*        quantiles over the policy's real steps of RMS_dims (probe(pred) - norm(o_t))
"""
import numpy as np
import torch
import torch.nn as nn

from wmx.data.replay import SequenceSampler
from wmx.models.rssm import mlp

HIDDEN, LAYERS, LR = 256, 2, 1e-3


class ObsProbe(nn.Module):
    def __init__(self, state_dim: int, obs_dim: int, mean: torch.Tensor, std: torch.Tensor):
        """mean, std: (O,) training-data observation statistics (the same ones the ensemble normalizes with)."""
        super().__init__()
        self.net = mlp(state_dim, HIDDEN, obs_dim, LAYERS)
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float())

    def norm(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.mean) / self.std

    def forward(self, pred_state: torch.Tensor) -> torch.Tensor:
        """Predicted normalized observation (..., O)."""
        return self.net(pred_state)

    @staticmethod
    def pairs(model, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """(model.predict(s_{t-1}, a_{t-1}), o_t) for every t >= 1 of the windows: (B*(T-1), S), (B*(T-1), O)."""
        B, T = batch["obs"].shape[:2]
        with torch.no_grad():
            s = model.filter(batch).view(B, T, -1)
            pred = model.predict(s[:, :-1].flatten(0, 1), batch["prev_action"][:, 1:].flatten(0, 1))
        return pred, batch["obs"][:, 1:].flatten(0, 1)

    def fit(self, model, sampler: SequenceSampler, steps: int, batch: int, rng: np.random.Generator,
            device: torch.device) -> "ObsProbe":
        """Adam on MSE(probe(pred), norm(o_t)) over training windows; the world model is frozen. Returns self, frozen."""
        opt = torch.optim.Adam(self.net.parameters(), lr=LR)
        for _ in range(steps):
            pred, obs = self.pairs(model, sampler.sample(batch, rng, device))
            loss = ((self(pred) - self.norm(obs)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return self.requires_grad_(False).eval()

    @torch.no_grad()
    def error(self, model, sampler: SequenceSampler, rng: np.random.Generator, device: torch.device,
              batches: int = 20, B: int = 64) -> float:
        """Held-out one-step error in normalized obs units (mean squared, as holdout_error always was)."""
        errs = []
        for _ in range(batches):
            pred, obs = self.pairs(model, sampler.sample(B, rng, device))
            errs.append(((self(pred) - self.norm(obs)) ** 2).mean().item())
        return float(np.mean(errs))

    @torch.no_grad()
    def step_error(self, model, s_prev: torch.Tensor, a_prev: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """RMS over dims of the probe's one-step error on real steps (B,): the shared delta proxy."""
        return (self(model.predict(s_prev, a_prev)) - self.norm(obs)).pow(2).mean(-1).sqrt()
