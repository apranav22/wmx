"""Unit tests for the vector-observation stack (ensemble, RSSM, TD-MPC2, planning, baselines) and tiny end-to-end
runs on Pendulum-v1 (classic control, no MuJoCo needed). CPU, seconds."""
import copy

import numpy as np
import pytest
import torch
from torch.distributions import kl_divergence

from wmx.config import load_config, make_config
from wmx.data.replay import SequenceSampler, load_dataset, select_budget, write_dataset
from wmx.models.ensemble import Ensemble
from wmx.models.rssm import WorldModel
from wmx.models.tdmpc2 import TDMPC2
from wmx.policies.actor_critic import GaussianActor, ImaginationAC
from wmx.policies.baselines import IQL, PPO
from wmx.policies.planning import plan
from wmx.train.vector import match_params
from wmx.utils import checksum, n_params

O, A = 3, 1  # Pendulum-v1


def fake_dataset(path, episodes=4, length=60, seed=0):
    rng = np.random.default_rng(seed)
    T = episodes * length
    is_first = np.arange(T) % length == 0
    write_dataset(path, obs=rng.normal(size=(T, O)).astype(np.float32),
                  action=rng.uniform(-1, 1, (T, A)).astype(np.float32), reward=rng.normal(size=T).astype(np.float32),
                  is_first=is_first, is_terminal=np.zeros(T, bool))
    return load_dataset(path)


MODELS = {
    "ensemble": lambda: Ensemble(O, A, 16, 2, 3, torch.zeros(O), torch.ones(O)),
    "rssm": lambda: WorldModel((16, 16, 0), (O,), A, 4, 4, 0.01, 1.0, 0.5, 0.1),
    "tdmpc2": lambda: TDMPC2(O, A, 16, 16, 0.99, 2),
}


@pytest.fixture
def batch(tmp_path):
    ds = fake_dataset(tmp_path)
    return SequenceSampler(ds, select_budget(ds, 200, np.random.default_rng(0))[0], 5, None).sample(
        4, np.random.default_rng(0), torch.device("cpu"))


@pytest.mark.parametrize("arch", MODELS)
def test_model_interface(arch, batch):
    model = MODELS[arch]()
    loss, _ = model.loss(batch)
    loss.backward()
    assert loss.isfinite()
    model.requires_grad_(False)
    s = model.filter(batch)
    assert s.shape == (20, model.state_dim)
    a = torch.rand(20, A) * 2 - 1
    s2, r, c = model.step(s, a)
    assert s2.shape == s.shape and r.shape == c.shape == (20,) and ((0 <= c) & (c <= 1)).all()
    s3, err, r_hat = model.observe_step(s, a, batch["obs"].flatten(0, 1), torch.zeros(20))
    assert s3.shape == s.shape and err.shape == r_hat.shape == (20,) and (err >= 0).all()
    assert model.one_step_pred(batch).shape == (4, 4, O)


def test_ensemble_uncertainty_and_disagreement(batch):
    model = MODELS["ensemble"]()
    s, a = model.filter(batch), torch.zeros(20, A)
    assert model.uncertainty(s, a).shape == model.disagreement(s, a).shape == (20,)
    assert (model.uncertainty(s, a) > 0).all()


def test_plan_with_zero_iterations_is_pi0(batch):
    model = MODELS["ensemble"]().requires_grad_(False)
    pi0 = GaussianActor(O, 16, A, 0.05, 1.0)
    s = model.filter(batch)
    d = plan(model, pi0, s, H=3, gamma=0.99, iters=0, pop=8, elites=2, temperature=0.0, terminal=None)
    assert torch.allclose(kl_divergence(d, pi0(s)), torch.zeros(20))
    d = plan(model, pi0, s, H=3, gamma=0.99, iters=2, pop=8, elites=2, temperature=1.0, terminal=None)
    assert (d.base_dist.scale >= 0.05).all() and (kl_divergence(d, pi0(s)) > 0).any()


def test_gaussian_ac_moves_pi_and_keeps_model_frozen(batch):
    model = MODELS["tdmpc2"]().requires_grad_(False)
    pi0 = GaussianActor(model.state_dim, 16, A, 0.05, 1.0).requires_grad_(False)
    pi = copy.deepcopy(pi0).requires_grad_(True)
    s = model.filter(batch)
    assert (kl_divergence(pi(s), pi0(s)) == 0).all()
    frozen = checksum(*model.parameters(), *pi0.parameters())
    ac = ImaginationAC(model, pi, 16, 0.99, 0.95, 1e-3, 1e-2, 1e-2, 0.98, 100.0, mopo=0.0)
    ac.update(s, batch["cont"].flatten(), H=3, train_actor=True)
    assert checksum(*model.parameters(), *pi0.parameters()) == frozen
    assert (kl_divergence(pi(s), pi0(s)) > 0).any()


def test_match_params():
    model, width = match_params(lambda w: Ensemble(O, A, w, 2, 3, torch.zeros(O), torch.ones(O)), 10_000)
    assert n_params(model) >= 10_000 > n_params(Ensemble(O, A, width - 8, 2, 3, torch.zeros(O), torch.ones(O)))


def test_iql_and_ppo_update(tmp_path):
    ds = fake_dataset(tmp_path)
    b = SequenceSampler(ds, select_budget(ds, 200, np.random.default_rng(0))[0], 2, None).sample(
        8, np.random.default_rng(0), torch.device("cpu"))
    logs = IQL((O,), A, False, 16, 4, 0.7, 3.0, 0.99, 0.005, 0.05, 1e-3).update(b)
    assert all(np.isfinite(v) for v in logs.values())
    ppo = PPO(O, 2, 16, 1e-3, torch.device("cpu"))
    s = torch.randn(10, O)
    with torch.no_grad():
        d = ppo.actor(s)
        a = d.sample()
        logp = d.log_prob(a)
    ppo.update(s, a, logp, torch.ones(10), torch.zeros(10), torch.tensor(0.0), 0.99, 0.95, 0.2, 0.0, 2, 5)


def test_mujoco_configs_load():
    load_config("configs/mujoco/base.yaml")
    for name in ("sac", "ppo", "iql"):
        load_config(f"configs/baselines/{name}.yaml")


@pytest.mark.parametrize("arch, optimizer", [("ensemble", "ac"), ("rssm", "ac"), ("tdmpc2", "ac"),
                                             ("ensemble", "plan"), ("tdmpc2", "plan")])
def test_pipeline_end_to_end(tmp_path, arch, optimizer):
    from wmx.train.vector import run
    fake_dataset(tmp_path / "data")
    cfg = make_config({**load_config("configs/mujoco/base.yaml").__dict__, "env_id": "Pendulum-v1",
                       "episode_length": 10, "data_dir": str(tmp_path / "data"), "model_cache_dir": str(tmp_path / "m"),
                       "device": "cpu", "N": 120, "holdout": 60, "arch": arch, "params": 3000, "layers": 2,
                       "members": 2, "stoch": 4, "classes": 4, "latent": 16, "num_q": 2, "wm_steps": 2, "batch": 2,
                       "seq_len": 4, "bc_steps": 2, "optimizer": optimizer, "ac_hidden": 16, "H": 3,
                       "critic_warmup": 1, "ac_steps": 4, "every": 2, "plan_iters": [0, 1], "plan_pop": 4,
                       "plan_elites": 2, "eval_episodes": 2, "imag_starts": 2, "probe_steps": 2,
                       "plan_alphas": [0.0, 0.5, 1.0]})
    df = run(cfg, tmp_path / "run")
    assert list(df.step) == ([0, 2, 4] if optimizer == "ac" else [0, 1])   # plan_axis: iters, plan_iters [0, 1]
    assert {"M_step", "M_total", "holdout_error_native", "bc_saturated_frac", "imag_diverged"} <= set(df.columns)
    assert all(f"delta_native_q{q}" in df for q in cfg.delta_quantiles)
    assert not (tmp_path / "run" / "ac_state.pt").exists()   # resume state is removed when the run finishes
    assert df.d_imag[0] < 1e-6 and df.d_real[0] < 1e-6 and (df.real_env_steps > 0).all()
    assert (tmp_path / "run" / "done").exists() and df.holdout_error.notna().all()


# --- fixes: parameter matching, CEM alpha axis, shared probe, divergence guard, resume, IQL, BC clamp ---

@pytest.mark.parametrize("arch", ["ensemble", "rssm", "tdmpc2"])
def test_params_match_step_counts_only_what_step_uses(arch):
    from wmx.train.vector import build
    from wmx.utils import n_params, n_step_params
    cfg = make_config({**load_config("configs/mujoco/base.yaml").__dict__, "arch": arch, "params": 200000,
                       "params_match": "step"})
    m, _ = build(cfg, 11, 3, torch.zeros(11), torch.ones(11))
    assert n_step_params(m) >= 200000 and n_step_params(m) <= n_params(m)
    # every parameter step() touches is counted, nothing else: gradients of step's outputs land only on STEP_MODULES
    s = torch.randn(4, m.state_dim) if arch != "tdmpc2" else m.encode(torch.randn(4, 11))
    s2, r, c = m.step(s.detach(), torch.rand(4, 3) * 2 - 1)
    (s2.sum() + r.sum() + c.sum()).backward()
    used = {n.split(".")[0] for n, p in m.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert m.STEP_MODULES is None or used == set(m.STEP_MODULES)


def test_plan_alpha_is_pi0_at_zero_and_monotone(batch):
    from torch.distributions import kl_divergence
    from wmx.models.ensemble import Ensemble
    from wmx.policies.planning import plan
    torch.manual_seed(0)
    model = Ensemble(3, 1, 16, 2, 2, torch.zeros(3), torch.ones(3)).eval()
    pi0 = GaussianActor(3, 16, 1, 0.05, 1.0)
    s = torch.randn(20, 3)
    p0 = pi0(s)
    kls = []
    for a in [0.0, 0.1, 0.3, 0.6, 1.0]:
        torch.manual_seed(1)   # same planner samples for every alpha
        kls.append(kl_divergence(plan(model, pi0, s, 3, 0.99, 3, 32, 4, 0.0, None, a), p0).mean().item())
    assert kls[0] == 0 and all(x <= y + 1e-9 for x, y in zip(kls, kls[1:])) and kls[-1] > 0


def test_guard_step_ends_diverged_rows():
    from wmx.models.ensemble import Ensemble
    from wmx.utils import guard_step
    m = Ensemble(3, 1, 8, 1, 1, torch.zeros(3), torch.ones(3))
    s = torch.tensor([[0.0, 1.0, 2.0], [float("nan"), 0, 0], [5e3, 0, 0]])
    s2, r, c, bad = guard_step(m, s, torch.tensor([1.0, 1.0, 1.0]), torch.ones(3))
    assert bad.tolist() == [False, True, True] and torch.isfinite(s2).all()
    assert r.tolist() == [1.0, 0.0, 0.0] and c.tolist() == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("arch", ["ensemble", "rssm", "tdmpc2"])
def test_obs_probe_fits_and_measures(tmp_path, arch):
    from wmx.data.replay import SequenceSampler, load_dataset, select_budget
    from wmx.models.probe import ObsProbe
    from wmx.train.vector import build
    fake_dataset(tmp_path / "d")
    ds = load_dataset(tmp_path / "d")
    eps, _ = select_budget(ds, 120, np.random.default_rng(0))
    smp = SequenceSampler(ds, eps, 4, None)
    O, A = ds["obs"].shape[1], ds["action"].shape[1]
    cfg = make_config({**load_config("configs/mujoco/base.yaml").__dict__, "arch": arch, "params": 3000, "layers": 2,
                       "members": 2, "stoch": 4, "classes": 4, "latent": 16, "num_q": 2})
    m, _ = build(cfg, O, A, torch.zeros(O), torch.ones(O))
    m.requires_grad_(False).eval()
    probe = ObsProbe(m.state_dim, O, torch.zeros(O), torch.ones(O))
    rng = np.random.default_rng(0)
    before = probe.error(m, smp, np.random.default_rng(1), torch.device("cpu"), batches=4, B=8)
    probe.fit(m, smp, 200, 8, rng, torch.device("cpu"))
    after = probe.error(m, smp, np.random.default_rng(1), torch.device("cpu"), batches=4, B=8)
    assert np.isfinite(after) and after < before


def test_ac_resumes_from_checkpoint(tmp_path):
    """Kill a run mid-optimization, restart it: it continues from the last checkpoint and ends like a full run."""
    import wmx.train.imagination as im
    from wmx.train.vector import run
    fake_dataset(tmp_path / "data")
    base = {**load_config("configs/mujoco/base.yaml").__dict__, "env_id": "Pendulum-v1", "episode_length": 10,
            "data_dir": str(tmp_path / "data"), "model_cache_dir": str(tmp_path / "m"), "device": "cpu", "N": 120,
            "holdout": 60, "arch": "ensemble", "params": 3000, "layers": 2, "members": 2, "wm_steps": 2, "batch": 2,
            "seq_len": 4, "bc_steps": 2, "ac_hidden": 16, "H": 3, "critic_warmup": 1, "ac_steps": 6, "every": 2,
            "eval_episodes": 2, "imag_starts": 2, "probe_steps": 2}
    calls, real = {"n": 0}, im.checkpoint

    def dying(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:                      # die at the step-4 checkpoint, after step 2's state was saved
            raise KeyboardInterrupt
        return real(*a, **k)

    im.checkpoint = dying
    try:
        with pytest.raises(KeyboardInterrupt):
            run(make_config(base), tmp_path / "run")
    finally:
        im.checkpoint = real
    assert (tmp_path / "run" / "ac_state.pt").exists() and not (tmp_path / "run" / "done").exists()
    df = run(make_config(base), tmp_path / "run")
    assert list(df.step) == [0, 2, 4, 6] and (tmp_path / "run" / "done").exists()


def test_iql_reward_scale_uses_complete_episodes(tmp_path):
    from wmx.data.replay import load_dataset
    from wmx.train.baselines import reward_scale
    fake_dataset(tmp_path / "d", episodes=4, length=60)
    ds = load_dataset(tmp_path / "d")
    starts = np.flatnonzero(ds["is_first"]).tolist()
    ends = starts[1:] + [len(ds["is_first"])]
    full = list(zip(starts, ends))
    rets = [float(ds["reward"][s + 1:e].sum()) for s, e in full]
    truncated = full[:3] + [(starts[3], starts[3] + 5)]   # a partial last episode must not set the minimum
    assert reward_scale(ds, truncated) == pytest.approx(1000 / (max(rets[:3]) - min(rets[:3])))


def test_bc_action_eps_caps_saturated_targets():
    pi = GaussianActor(2, 8, 1, 0.05, 1.0)
    s, a = torch.zeros(1, 2), torch.ones(1, 1)
    assert pi.log_prob_data(s, a, 1e-3).item() > pi.log_prob_data(s, a).item()   # 1e-6 default: atanh -> 7.25


def test_bon_rows_and_exact_d(tmp_path):
    from wmx.train.vector import run
    fake_dataset(tmp_path / "data")
    cfg = make_config({**load_config("configs/mujoco/base.yaml").__dict__, "env_id": "Pendulum-v1",
                       "episode_length": 10, "data_dir": str(tmp_path / "data"), "model_cache_dir": str(tmp_path / "m"),
                       "device": "cpu", "N": 120, "holdout": 60, "arch": "ensemble", "params": 3000, "layers": 2,
                       "members": 2, "wm_steps": 2, "batch": 2, "seq_len": 4, "bc_steps": 2, "optimizer": "bon",
                       "ac_hidden": 16, "eval_episodes": 2, "imag_starts": 2, "probe_steps": 2, "bon_pool": 8,
                       "bon_horizon": 5, "bon_starts": 2})
    df = run(cfg, tmp_path / "run")
    assert list(df.n) == [1, 2, 4, 8] and list(df.step) == [0, 1, 2, 3]
    assert np.allclose(df.d_real, np.sqrt(np.log(df.n) - (df.n - 1) / df.n)) and df.d_real[0] == 0
    assert list(df.selected) == [16, 8, 4, 2] and (df.imagined_return.diff().dropna() >= -1e-6).all()
    assert (tmp_path / "run" / "done").exists()


def test_open_loop_replay_is_deterministic():
    """best-of-n replays each sequence from the same start state: same seed -> same obs and same return."""
    from wmx.envs.vector import VectorEnv
    env = VectorEnv("HalfCheetah-v5", {}, 50, 0.0, False, None, 0)
    acts = np.random.default_rng(0).uniform(-1, 1, (30, env.act_dim)).astype(np.float32)
    out = []
    for _ in range(2):
        env.seed = 123
        o = env.reset()
        out.append((o, sum(env.step(a)[1] for a in acts)))
    assert np.array_equal(out[0][0], out[1][0]) and out[0][1] == out[1][1]


def test_early_checkpoints(tmp_path):
    from wmx.train.vector import run
    fake_dataset(tmp_path / "data")
    cfg = make_config({**load_config("configs/mujoco/base.yaml").__dict__, "env_id": "Pendulum-v1",
                       "episode_length": 10, "data_dir": str(tmp_path / "data"), "model_cache_dir": str(tmp_path / "m"),
                       "device": "cpu", "N": 120, "holdout": 60, "arch": "ensemble", "params": 3000, "layers": 2,
                       "members": 2, "wm_steps": 2, "batch": 2, "seq_len": 4, "bc_steps": 2, "ac_hidden": 16, "H": 3,
                       "critic_warmup": 1, "ac_steps": 8, "every": 4, "early_checkpoints": [1, 2],
                       "eval_episodes": 2, "imag_starts": 2, "probe_steps": 2})
    assert list(run(cfg, tmp_path / "run").step) == [0, 2, 3, 4, 8]   # early steps are counted from critic_warmup = 1


def test_pi0_temperature_scales_std_and_keeps_d0(tmp_path):
    pi = GaussianActor(3, 8, 2, 0.05, 1.0)
    s = torch.randn(4, 3)
    full = pi(s).base_dist.scale
    pi.temperature = 0.3
    assert torch.allclose(pi(s).base_dist.scale, 0.3 * full)
    from wmx.train.vector import run
    fake_dataset(tmp_path / "data")
    cfg = make_config({**load_config("configs/mujoco/base.yaml").__dict__, "env_id": "Pendulum-v1",
                       "episode_length": 10, "data_dir": str(tmp_path / "data"), "model_cache_dir": str(tmp_path / "m"),
                       "device": "cpu", "N": 120, "holdout": 60, "arch": "ensemble", "params": 3000, "layers": 2,
                       "members": 2, "wm_steps": 2, "batch": 2, "seq_len": 4, "bc_steps": 2, "ac_hidden": 16, "H": 3,
                       "critic_warmup": 1, "ac_steps": 4, "every": 2, "early_checkpoints": [],
                       "eval_episodes": 2, "imag_starts": 2, "probe_steps": 2, "pi0_temperature": 0.5})
    df = run(cfg, tmp_path / "run")
    assert df.d_real[0] == 0 and df.d_imag[0] == 0 and (df.pi0_temperature == 0.5).all()
