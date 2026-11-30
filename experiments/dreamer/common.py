"""Shared helpers for our Dreamer drivers: config loading and Crafter envs.

Importing this module puts the vendored dreamerv3-torch on sys.path, so drivers
can then `import models, tools, networks` from it.
"""

import argparse
import pathlib
import sys

import numpy as np
from ruamel.yaml import YAML

HERE = pathlib.Path(__file__).resolve().parent
VENDOR = HERE.parents[1] / "third_party" / "dreamerv3_torch"
sys.path.insert(0, str(VENDOR))

import tools  # noqa: E402  (vendored)
import torch  # noqa: E402

# Distribution argument checks cost ~20% of a training update (many tiny ops/syncs).
torch.distributions.Distribution.set_default_validate_args(False)


def achievements():
    import crafter

    return list(crafter.constants.achievements)


def _recursive_update(base, update):
    for key, value in update.items():
        if isinstance(value, dict) and key in base:
            _recursive_update(base[key], value)
        else:
            base[key] = value


def load_config(names, argv=()):
    """Merge `defaults` + named blocks (vendored configs.yaml, then ours) and
    parse `--key value` overrides from argv, like upstream dreamer.py."""
    yaml = YAML(typ="safe", pure=True)
    blocks = yaml.load((VENDOR / "configs.yaml").read_text())
    blocks.update(yaml.load((HERE / "configs.yaml").read_text()))
    merged = {}
    for name in ["defaults", *names]:
        if name not in blocks:
            raise KeyError(f"unknown config block {name!r}")
        _recursive_update(merged, blocks[name])
    parser = argparse.ArgumentParser()
    for key, value in sorted(merged.items()):
        arg_type = tools.args_type(value)
        parser.add_argument(f"--{key}", type=arg_type, default=arg_type(value))
    return parser.parse_args(list(argv))


def make_crafter_env(config, seed):
    """Crafter with the same wrappers as dreamer.make_env, but an explicit seed."""
    import envs.crafter as crafter
    import envs.wrappers as wrappers

    task = config.task.split("_", 1)[1]
    env = crafter.Crafter(task, config.size, seed=seed)
    env = wrappers.OneHotAction(env)
    env = wrappers.TimeLimit(env, config.time_limit)
    env = wrappers.SelectAction(env, key="action")
    return env


def crafter_score(success_rates):
    """Crafter score: geometric mean of (1 + success %) minus 1, over achievements."""
    rates = 100.0 * np.asarray(success_rates, dtype=np.float64)
    return float(np.exp(np.mean(np.log1p(rates))) - 1.0)
