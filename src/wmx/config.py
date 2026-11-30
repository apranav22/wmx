"""Experiment configs: YAML -> frozen dataclasses with no defaults. Missing or unknown fields raise."""
from dataclasses import dataclass
from pathlib import Path

import yaml

from wmx.models.rssm import SIZES
from wmx.envs.frozenlake import STOCK_SIZES
from wmx.models.tabular import FILL_RULES


@dataclass(frozen=True)
class FrozenLakeConfig:
    task: str                     # "frozenlake"
    exp: str                      # experiment name (sweep file stem)
    seed: int
    map_name: str                 # "4x4", "8x8" (stock) or "random"
    map_size: int                 # side length; must match a stock map's
    map_p: float                  # random maps: frozen-tile probability (stock: unused)
    map_seed: int                 # random maps: fixes the layout across data seeds (stock: unused)
    time_limit: int               # env time limit; >= H
    slippery: bool
    N: int                        # offline transitions
    data_eps: float               # random-action prob of the data policy
    data_vi_gamma: float          # discount used only to compute the optimal data policy
    fill: str                     # unseen (s,a) fill rule, one of FILL_RULES
    pi0_eps: float                # pi0 smoothing (open decision, CONTEXT.md §3.5)
    gamma: float                  # discount of the optimized/evaluated return (open decision)
    H: int                        # episode horizon; <= env time limit
    optimizer: str                # "pg" (exact policy gradient) | "bok" (best-of-K planning arm)
    lr: float                     # SGD step size of exact PG (unused by bok)
    steps: int                    # PG steps (run far past the true-return peak); bok: max K, rows at K = 1, 2, 4, ...
    every: int                    # checkpoint interval
    delta_quantiles: list[float]  # logged quantiles of delta (open decision: which is primary)
    mc_episodes: int              # real rollouts for the end-of-run evaluation check

    def __post_init__(self) -> None:
        checks = {
            "task must be 'frozenlake'": self.task == "frozenlake",
            f"fill must be in {FILL_RULES}": self.fill in FILL_RULES,
            "optimizer in pg/bok": self.optimizer in ("pg", "bok"),
            "map_name in 4x4, 8x8, random; map_size matches a stock map":
                self.map_name == "random" or STOCK_SIZES.get(self.map_name) == self.map_size,
            "map_size >= 2, 0 < map_p <= 1": self.map_size >= 2 and 0 < self.map_p <= 1,
            "time_limit >= H": self.time_limit >= self.H,
            "0 < pi0_eps <= 1": 0 < self.pi0_eps <= 1,
            "0 <= data_eps <= 1": 0 <= self.data_eps <= 1,
            "0 < gamma <= 1 and 0 < data_vi_gamma < 1": 0 < self.gamma <= 1 and 0 < self.data_vi_gamma < 1,
            "N, H, lr, steps, every, mc_episodes > 0": min(self.N, self.H, self.lr, self.steps, self.every,
                                                         self.mc_episodes) > 0,
            "delta_quantiles in (0, 1]": len(self.delta_quantiles) > 0 and all(0 < q <= 1 for q in self.delta_quantiles),
        }
        failed = [k for k, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"bad config: {failed}")


@dataclass(frozen=True)
class CrafterConfig:
    task: str                     # "crafter"
    exp: str
    seed: int
    held_out: bool                # set by the sweep: cell held out for extrapolation (largest N or size)
    device: str                   # "auto" | "cpu" | "mps" | "cuda"
    data_dir: str                 # converted offline dataset (scripts/convert_dreamer_replay.py)
    model_cache_dir: str          # trained world models / pi0 shared across H (keyed by their config)
    N: int                        # offline transitions
    size: str                     # world-model size, key of models.rssm.SIZES
    stoch: int                    # categorical latents
    classes: int                  # classes per latent
    latent_unimix: float          # uniform mix in latent distributions
    wm_steps: int
    wm_lr: float
    batch: int                    # sequences per world-model / BC / AC batch
    seq_len: int
    kl_free: float                # free nats
    kl_dyn: float
    kl_rep: float
    grad_clip: float
    pi0_eps: float                # pi0 (and pi) uniform mix, keeps pi0 > 0 (open decision)
    bc_steps: int
    bc_lr: float
    H: int                        # imagination horizon
    gamma: float                  # open decision
    lam: float
    entropy: float                # actor entropy bonus (open decision: limits how far d can grow)
    actor_lr: float
    critic_lr: float
    slow_decay: float
    critic_warmup: int            # AC steps training only the critic before the actor moves
    ac_steps: int                 # far past the usual stopping point
    every: int                    # checkpoint interval (AC steps)
    eval_episodes: int            # real episodes per checkpoint
    imag_starts: int              # imagined episodes per checkpoint (from real first frames)
    episode_length: int           # Crafter time limit; also the imagined-episode cap
    delta_quantiles: list[float]

    def __post_init__(self) -> None:
        checks = {
            "task must be 'crafter'": self.task == "crafter",
            f"size must be in {list(SIZES)}": self.size in SIZES,
            "device in auto/cpu/mps/cuda": self.device in ("auto", "cpu", "mps", "cuda"),
            "0 < pi0_eps < 1 and 0 <= latent_unimix < 1": 0 < self.pi0_eps < 1 and 0 <= self.latent_unimix < 1,
            "0 < gamma <= 1, 0 <= lam <= 1, 0 <= slow_decay < 1": 0 < self.gamma <= 1 and 0 <= self.lam <= 1
            and 0 <= self.slow_decay < 1,
            "0 <= critic_warmup <= ac_steps": 0 <= self.critic_warmup <= self.ac_steps,
            "positive sizes/steps": min(self.N, self.stoch, self.classes, self.wm_steps, self.batch, self.seq_len,
                                        self.bc_steps, self.H, self.ac_steps, self.every, self.eval_episodes,
                                        self.imag_starts, self.episode_length) > 0,
            "delta_quantiles in (0, 1]": len(self.delta_quantiles) > 0 and all(0 < q <= 1 for q in self.delta_quantiles),
        }
        failed = [k for k, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"bad config: {failed}")


def _check(checks: dict[str, bool]) -> None:
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"bad config: {failed}")


@dataclass(frozen=True)
class EnvFields:
    """The real environment (envs/vector.make_env). env_id 'crafter' selects Crafter (other env fields unused)."""
    env_id: str                   # gymnasium id, e.g. HalfCheetah-v5, CartPole-v1, gym_pusht/PushT-v0, or crafter
    env_kwargs: dict              # passed to gym.make, e.g. {terminate_when_unhealthy: false}
    episode_length: int           # time limit; also caps imagined episodes
    sticky: float                 # sticky-action probability (Task 5)
    sparse_reward: bool           # reward 1 only at the time limit (Task 5, CartPole)
    friction: float | None        # Push-T friction (Task 5), null = env default

    def env_checks(self) -> dict[str, bool]:
        return {"0 <= sticky < 1": 0 <= self.sticky < 1, "episode_length > 0": self.episode_length > 0}


ARCHS = ("ensemble", "rssm", "tdmpc2")


@dataclass(frozen=True)
class VectorConfig(EnvFields):
    """Task 3 (MuJoCo) and Task 5 (ablations): vector-observation world models, imagination AC or CEM/MPPI."""
    task: str                     # "vector"
    exp: str
    seed: int
    held_out: bool
    device: str
    data_dir: str
    model_cache_dir: str
    N: int                        # offline transitions for training
    holdout: int                  # transitions from other episodes for the held-out one-step error
    arch: str                     # ensemble | rssm | tdmpc2
    params: int                   # target parameter count; the width is the smallest reaching it (equal-params match)
    params_match: str             # step: count only the parameters model.step uses (the imagination dynamics, reward
                                  # and continue heads); total: every parameter (encoders, decoders, Q heads too)
    layers: int                   # ensemble MLP depth
    members: int                  # ensemble size
    stoch: int                    # rssm
    classes: int                  # rssm
    latent_unimix: float          # rssm
    kl_free: float                # rssm
    kl_dyn: float                 # rssm
    kl_rep: float                 # rssm
    latent: int                   # tdmpc2 latent dim (multiple of 8)
    num_q: int                    # tdmpc2 Q-ensemble size
    wm_steps: int
    wm_lr: float
    batch: int
    seq_len: int                  # >= 2 (ensemble), >= 3 (tdmpc2)
    grad_clip: float
    pi0_eps: float                # pi0 smoothing: min std (continuous) or uniform mix (discrete) (open decision)
    max_std: float                # Gaussian actor max std
    pi0_temperature: float        # pi0's std is scaled by this after BC (1 = the BC fit); the optimized policy inherits it
    bc_steps: int
    bc_lr: float
    bc_action_eps: float          # BC fits atanh(clamp(a, -1 + eps, 1 - eps)); saturated actions become finite outliers
    probe_steps: int              # Adam steps of the shared obs probe (held-out error and delta, comparable across archs)
    optimizer: str                # ac | plan (CEM if plan_temperature == 0, else MPPI) | bon (best-of-n sequences)
    mopo_lambda: float            # MOPO penalty r - lambda u(s, a); ensemble only, 0 = off
    ac_hidden: int
    H: int                        # imagination / planning horizon
    gamma: float                  # open decision
    lam: float
    entropy: float                # open decision
    actor_lr: float
    critic_lr: float
    slow_decay: float
    critic_warmup: int
    ac_steps: int
    every: int
    early_checkpoints: list[int]  # extra checkpoint steps before the first `every` (the true-return peak can be there)
    plan_iters: list[int]         # planner iterations, one row each (0 = pi0) when plan_axis = iters
    plan_axis: str                # iters: rows = plan_iters; alpha: rows = plan_alphas at max(plan_iters) iterations
    plan_alphas: list[float]      # executed first-step Gaussian = pi0 moved a fraction alpha toward the planner's
    bon_pool: int                 # best-of-n: sequences sampled per start state (power of 2; n = 1, 2, ..., bon_pool)
    bon_horizon: int              # best-of-n: length of each open-loop action sequence (real steps replayed)
    bon_starts: int               # best-of-n: real start states (each with its own pool)
    plan_pop: int
    plan_elites: int
    plan_temperature: float
    eval_episodes: int
    imag_starts: int
    delta_quantiles: list[float]

    def __post_init__(self) -> None:
        _check(self.env_checks() | {
            "task must be 'vector'": self.task == "vector",
            f"arch in {ARCHS}": self.arch in ARCHS,
            "optimizer in ac/plan/bon": self.optimizer in ("ac", "plan", "bon"),
            "bon_pool a power of 2": self.bon_pool > 0 and self.bon_pool & (self.bon_pool - 1) == 0,
            "mopo_lambda >= 0 and only for ensemble": self.mopo_lambda == 0 or (self.mopo_lambda > 0 and
                                                                                 self.arch == "ensemble"),
            "device in auto/cpu/mps/cuda": self.device in ("auto", "cpu", "mps", "cuda"),
            "0 < pi0_eps < max_std": 0 < self.pi0_eps < self.max_std,
            "seq_len >= 3": self.seq_len >= 3,
            "0 < gamma <= 1, 0 <= lam <= 1, 0 <= slow_decay < 1": 0 < self.gamma <= 1 and 0 <= self.lam <= 1
            and 0 <= self.slow_decay < 1,
            "0 <= critic_warmup <= ac_steps": 0 <= self.critic_warmup <= self.ac_steps,
            "0 < plan_elites <= plan_pop, plan_iters >= 0": 0 < self.plan_elites <= self.plan_pop
            and all(i >= 0 for i in self.plan_iters) and self.plan_temperature >= 0,
            "params_match in step/total": self.params_match in ("step", "total"),
            "0 < pi0_temperature <= 1": 0 < self.pi0_temperature <= 1,
            "early_checkpoints ascending, >= 0": self.early_checkpoints == sorted(set(self.early_checkpoints))
            and all(s >= 0 for s in self.early_checkpoints),
            "plan_axis in iters/alpha": self.plan_axis in ("iters", "alpha"),
            "plan_iters ascending from 0": self.plan_iters[0] == 0 and self.plan_iters == sorted(self.plan_iters),
            "plan_alphas ascending in [0, 1] from 0": self.plan_alphas[0] == 0 and self.plan_alphas ==
            sorted(self.plan_alphas) and self.plan_alphas[-1] <= 1,
            "0 < bc_action_eps < 0.5": 0 < self.bc_action_eps < 0.5,
            "positive sizes/steps": min(self.N, self.holdout, self.params, self.layers, self.members, self.stoch,
                                        self.classes, self.latent, self.num_q, self.wm_steps, self.batch, self.bc_steps,
                                        self.ac_hidden, self.H, self.ac_steps, self.every, self.eval_episodes,
                                        self.imag_starts, self.probe_steps, self.bon_horizon, self.bon_starts) > 0,
            "delta_quantiles in (0, 1]": len(self.delta_quantiles) > 0 and all(0 < q <= 1 for q in self.delta_quantiles),
        })


@dataclass(frozen=True)
class SACConfig(EnvFields):
    """True-simulator RL ceiling for continuous actions (Haarnoja et al. 2018)."""
    task: str                     # "sac"
    exp: str
    seed: int
    device: str
    steps: int                    # env steps
    start_steps: int              # uniform-random actions before learning
    buffer: int
    batch: int
    lr: float
    hidden: int
    gamma: float
    tau: float                    # target EMA rate
    eval_every: int
    eval_episodes: int

    def __post_init__(self) -> None:
        _check(self.env_checks() | {"task must be 'sac'": self.task == "sac", "0 < tau <= 1": 0 < self.tau <= 1,
                                    "start_steps < steps": 0 <= self.start_steps < self.steps})


@dataclass(frozen=True)
class PPOConfig(EnvFields):
    """True-simulator RL ceiling for discrete actions (Schulman et al. 2017)."""
    task: str                     # "ppo"
    exp: str
    seed: int
    device: str
    steps: int                    # env steps
    rollout: int                  # env steps per update
    epochs: int
    minibatch: int
    lr: float
    hidden: int
    gamma: float
    lam: float                    # GAE
    clip: float
    entropy: float
    eval_every: int
    eval_episodes: int

    def __post_init__(self) -> None:
        _check(self.env_checks() | {"task must be 'ppo'": self.task == "ppo",
                                    "minibatch <= rollout": 0 < self.minibatch <= self.rollout})


@dataclass(frozen=True)
class IQLConfig(EnvFields):
    """Model-free offline baseline on the same data (Kostrikov et al. 2022)."""
    task: str                     # "iql"
    exp: str
    seed: int
    device: str
    data_dir: str
    N: int
    steps: int
    batch: int
    lr: float
    hidden: int
    depth: int                    # CNN depth for image obs (Crafter)
    gamma: float
    tau: float                    # Q-target EMA rate
    expectile: float
    beta: float                   # AWR inverse temperature
    pi_eps: float                 # actor smoothing (min std / uniform mix)
    normalize_reward: bool        # IQL paper (MuJoCo): r * 1000 / (max - min episode return in the data)
    eval_deterministic: bool      # IQL paper: evaluate the policy's mean (continuous) / mode (discrete) action
    eval_every: int
    eval_episodes: int

    def __post_init__(self) -> None:
        _check(self.env_checks() | {"task must be 'iql'": self.task == "iql",
                                    "0.5 <= expectile < 1": 0.5 <= self.expectile < 1})


@dataclass(frozen=True)
class SokobanConfig:
    """Task 4: Sokoban with a fine-tuned Qwen text world model; best-of-K or GRPO over a board-MLP policy."""
    task: str                     # "sokoban"
    exp: str
    seed: int
    device: str
    size: int                     # board side incl. walls
    n_boxes: int
    reverse_steps: int            # level generator difficulty
    episode_length: int
    N: int                        # offline transitions
    data_eps: float               # random-action prob of the (optimal) data policy
    model_name: str               # Hugging Face id of the base LM
    model_cache_dir: str
    wm_steps: int
    wm_lr: float
    wm_batch: int
    temperature: float            # WM sampling temperature (1.0 = the model's own distribution)
    gen_batch: int                # generation chunk size
    pi0_eps: float                # pi0 smoothing (open decision)
    hidden: int
    bc_steps: int
    bc_lr: float
    optimizer: str                # bok | grpo
    K_values: list[int]           # bok: one row per K
    starts: int                   # evaluation start levels (fixed per run)
    H: int                        # grpo: imagined steps per rollout from dataset boards
    group: int                    # grpo: G rollouts per start board
    batch_starts: int             # grpo: start boards per update
    updates: int
    lr: float
    clip: float
    kl_coef: float                # KL(pi || pi0) penalty; 0 lets d grow freely (CONTEXT.md Task 4)
    ppo_epochs: int
    every: int
    delta_pairs: int              # (board, action) pairs per checkpoint for delta
    delta_quantiles: list[float]

    def __post_init__(self) -> None:
        _check({
            "task must be 'sokoban'": self.task == "sokoban",
            "optimizer in bok/grpo": self.optimizer in ("bok", "grpo"),
            "0 < pi0_eps < 1, 0 <= data_eps <= 1": 0 < self.pi0_eps < 1 and 0 <= self.data_eps <= 1,
            "kl_coef >= 0, 0 < clip < 1": self.kl_coef >= 0 and 0 < self.clip < 1,
            "K_values >= 1": len(self.K_values) > 0 and min(self.K_values) >= 1,
            "group >= 2": self.group >= 2,
            "size >= 4": self.size >= 4,
            "positive sizes/steps": min(self.n_boxes, self.episode_length, self.N, self.wm_steps, self.wm_batch,
                                        self.gen_batch, self.hidden, self.bc_steps, self.starts, self.H,
                                        self.batch_starts, self.updates, self.ppo_epochs, self.every,
                                        self.delta_pairs) > 0,
            "delta_quantiles in (0, 1]": len(self.delta_quantiles) > 0 and all(0 < q <= 1 for q in self.delta_quantiles),
        })


@dataclass(frozen=True)
class TabularConfig:
    """Exact tabular pipeline on the maze family (src/wmx/train/tabular.py; docs/METRICS.md 'Exact tabular';
    exploratory-study-0 and study E1-E6)."""
    task: str                     # "tabular"
    exp: str
    seed: int                     # base seed; env/data/model/opt seeds are spawned from it unless set explicitly
    held_out: bool                # set by the sweep: a held-out environment / configuration (E6)
    env_seed: int | None          # map == 'random' only
    data_seed: int | None
    model_seed: int | None        # unused by the deterministic Dirichlet model; logged for sampled/neural models
    opt_seed: int | None          # best-of-K candidate sampling; exact PG is deterministic
    map: str                      # map file | 'random:RxC:SEED' | 'random' (maze_gen, seeded by env_seed)
    maze_gen: dict | None         # map == 'random': {rows, cols, p_wall, p_hazard, placement, min_path}
    slip: float
    step_cost: float
    reward_on: str                # enter (reward on entering G, G/H terminal) | state (reward in G, G/H absorbing)
    gamma: float                  # return discount, < 1
    plan_gamma: float             # discount used only to build the data and reference route policies (fixed across gamma)
    condition: str                # oracle | fixed (pi0 only) | learned | injected (true T + localized perturbation)
    N: int                        # offline transitions; same data seed => the N-dataset is a prefix of any larger one
    data_episode_len: int
    behavior_route: str           # data policy: optimal policy restricted to route a | b | all, + behavior_eps uniform
    behavior_eps: float
    p_B: float                    # per-episode probability that the data policy follows route B instead (maps with b)
    ref_route: str                # pi0 = (1 - ref_eps) * route policy + ref_eps * uniform; fixed for every N, p_B, seed
    ref_eps: float
    a0: float                     # Dirichlet prior strength of T_hat
    reward_model: str             # known (the maze's reward functions with T_hat) | learned (empirical mean per (s, a))
    reward_prior: float           # learned reward of unseen (s, a)
    term_model: str               # known (terminal / absorbing cells given) | learned (from data)
    inject_cells: str | None      # injected: a route label ('b') or cells 'row,col;row,col'
    inject_mag: float             # injected: T' = (1 - mag) T + mag * delta(target) at the chosen (s, a)
    inject_sign: int              # +1: target = reachable cell with the highest true optimal value; -1: the lowest
    optimizer: str                # pg | pg_kl (penalty kl_coef * model trajectory KL) | bok (best-of-K policies)
    kl_coef: float
    K_log2_max: int               # bok: checkpoints at K = 1, 2, 4, ..., 2^K_log2_max
    kl_gamma: float               # trajectory-KL geometric stopping (1 = none)
    kl_H: int | None              # trajectory-KL time limit (None = none; needed when kl_gamma = 1)
    lr: float
    steps: int
    every: int
    save_local: bool              # save per-(s, a) occupancy / error / contribution arrays per checkpoint (E2)

    def __post_init__(self) -> None:
        _check({
            "task must be 'tabular'": self.task == "tabular",
            "condition in oracle/fixed/learned/injected": self.condition in ("oracle", "fixed", "learned", "injected"),
            "optimizer in pg/pg_kl/bok": self.optimizer in ("pg", "pg_kl", "bok"),
            "reward_model, term_model in known/learned": {self.reward_model, self.term_model} <= {"known", "learned"},
            "reward_on in enter/state": self.reward_on in ("enter", "state"),
            "behavior_route, ref_route in a/b/all": {self.behavior_route, self.ref_route} <= {"a", "b", "all"},
            "0 < gamma, plan_gamma < 1": 0 < self.gamma < 1 and 0 < self.plan_gamma < 1,
            "0 < behavior_eps, ref_eps <= 1": 0 < self.behavior_eps <= 1 and 0 < self.ref_eps <= 1,
            "0 <= p_B <= 1, 0 <= inject_mag <= 1, inject_sign = +-1": 0 <= self.p_B <= 1
            and 0 <= self.inject_mag <= 1 and self.inject_sign in (1, -1),
            "injected needs inject_cells": self.condition != "injected" or self.inject_cells is not None,
            "map 'random' needs maze_gen": self.map != "random" or self.maze_gen is not None,
            "0 <= slip <= 1, a0 > 0, kl_coef >= 0": 0 <= self.slip <= 1 and self.a0 > 0 and self.kl_coef >= 0,
            "0 < kl_gamma <= 1; kl_gamma = 1 needs kl_H": 0 < self.kl_gamma <= 1
            and (self.kl_gamma < 1 or self.kl_H is not None),
            "N, data_episode_len, lr, steps, every, K_log2_max > 0 (kl_H > 0 if set)": min(
                self.N, self.data_episode_len, self.lr, self.steps, self.every, self.K_log2_max, self.kl_H or 1) > 0,
        })


Config = (FrozenLakeConfig | CrafterConfig | VectorConfig | SACConfig | PPOConfig | IQLConfig | SokobanConfig
          | TabularConfig)
CONFIGS = {"frozenlake": FrozenLakeConfig, "crafter": CrafterConfig, "vector": VectorConfig, "sac": SACConfig,
           "ppo": PPOConfig, "iql": IQLConfig, "sokoban": SokobanConfig, "tabular": TabularConfig}


def make_config(d: dict) -> Config:
    """Build the config dataclass for d['task']."""
    return CONFIGS[d["task"]](**d)


def load_config(path: str | Path) -> Config:
    return make_config(yaml.safe_load(Path(path).read_text()))
