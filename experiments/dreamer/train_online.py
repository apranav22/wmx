"""
Part (a): stock online DreamerV3 on Crafter, with logging we need.

Runs the vendored dreamer.main unchanged, plus:
  - crafter_score and success/<achievement> over the last 100 train episodes;
  - eval_crafter_score and eval_success/<achievement> over each eval round;
  - no video logging unless --video_pred_log True (needs moviepy).
Episodes land in <logdir>/train_eps/*.npz; that folder is the offline dataset
for part (b). Re-running with the same --logdir resumes from latest.pt.

Usage:
  python experiments/dreamer/train_online.py --size size_s --logdir runs/online_s
  python experiments/dreamer/train_online.py --size size_xs --extra smoke --logdir runs/smoke
  (any config key can be overridden, e.g. --steps 5e5 --seed 1)
"""

import argparse
import collections

import numpy as np

from common import crafter_score, load_config
import tools  # vendored

ACH_PREFIX = "log_achievement_"


def add_crafter_logging(window=100):
    """Wrap tools.Logger so achievement flags become Crafter scores.

    simulate() calls logger.scalar(log_achievement_<k>, 0/1) once per finished
    episode (see the patched envs/crafter.py), then writes one row per train
    episode or one row per eval round."""
    recent = collections.deque(maxlen=window)
    scalar, write = tools.Logger.scalar, tools.Logger.write

    def patched_scalar(self, name, value):
        if name.startswith(ACH_PREFIX):
            episodes = self.__dict__.setdefault("_ach_episodes", [{}])
            if name in episodes[-1]:  # a new episode's flags start
                episodes.append({})
            episodes[-1][name[len(ACH_PREFIX):]] = float(value)
        scalar(self, name, value)

    def patched_write(self, fps=False, step=False):
        episodes = [e for e in self.__dict__.pop("_ach_episodes", []) if e]
        if episodes:
            names = sorted(episodes[0])
            if "eval_return" in self._scalars:
                rates = {k: np.mean([e.get(k, 0.0) for e in episodes]) for k in names}
                for k in names:  # raw flags would only describe the last episode
                    self._scalars.pop(ACH_PREFIX + k, None)
                self._scalars["eval_crafter_score"] = crafter_score(list(rates.values()))
                self._scalars.update({f"eval_success/{k}": r for k, r in rates.items()})
            else:
                recent.extend(episodes)
                rates = {k: np.mean([e.get(k, 0.0) for e in recent]) for k in names}
                self._scalars["crafter_score"] = crafter_score(list(rates.values()))
                self._scalars.update({f"success/{k}": r for k, r in rates.items()})
        write(self, fps=fps, step=step)

    tools.Logger.scalar = patched_scalar
    tools.Logger.write = patched_write


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--size", default="size_s", help="size preset in configs.yaml")
    parser.add_argument("--extra", nargs="*", default=[], help="more config blocks, e.g. smoke")
    args, remaining = parser.parse_known_args()
    config = load_config(["crafter", "crafter_ours", args.size, *args.extra], remaining)
    if config.logdir is None:
        raise SystemExit("pass --logdir")
    if not config.video_pred_log:
        tools.Logger.video = lambda self, name, value: None
    add_crafter_logging()

    import dreamer  # vendored; imported late so the patches above are in place

    dreamer.main(config)


if __name__ == "__main__":
    main()
