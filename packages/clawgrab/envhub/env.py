"""ClawGrab-v6 for LeRobot EnvHub: lerobot-eval --env.type=envhub --env.hub_path=<this folder or repo>.

LeRobot 0.7.1 imports this file, calls make_env to get the per-env factories of each task, and
builds the envs itself (LocalVectorEnv, no autoreset). One suite, "clawgrab", has two tasks:
"reference" (every episode starts the claw at START) and "random" (a start drawn per episode).
lerobot-eval seeds env i of batch b with seed + b * n_envs + i, and that seed is the episode
index, so with --seed=0 the episodes run in the order of the published evaluation set.

Options (--env.make_env_kwargs): split ("test" or "validation", default "test") and start
("reference" or "random"; None keeps both tasks).
"""

import os
import sys

try:
    import clawgrab  # noqa: F401
except ImportError:                                   # a copy of the package next to this file
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gymnasium as gym

from clawgrab.constants import IMG
from clawgrab.gym_env import ACTION_NAMES, STATE_NAMES, ClawGrabGym

SUITE = "clawgrab"
TASKS = ("reference", "random")
SPLITS = ("test", "validation")


def _factory(split, start):
    """A function that builds one ClawGrabGym; the physics waits for its first reset.

    Args:
        split: split that a reset seed selects.
        start: "reference" or "random".

    Returns:
        a callable with no arguments returning a ClawGrabGym.
    """
    def make():
        """Build the env.

        Args:
            None.

        Returns:
            a ClawGrabGym.
        """
        return ClawGrabGym(split=split, start=start)
    return make


def make_env(n_envs=1, use_async_envs=False, split="test", start=None, **kwargs):
    """The vector envs of every task, as LeRobot EnvHub expects them.

    Args:
        n_envs: envs per vector env.
        use_async_envs: AsyncVectorEnv instead of SyncVectorEnv. LeRobot only reads the
            factories and runs async envs its own way, so this matters only outside LeRobot.
        split: split that a reset seed selects.
        start: "reference" or "random" to keep one task; None keeps both.
        **kwargs: other options; "cfg" is passed by LeRobot for provider configs and ignored.

    Returns:
        {"clawgrab": {task: vector_env}} with task in TASKS, each an unwrapped
        gym.vector.SyncVectorEnv (or AsyncVectorEnv) of n_envs ClawGrabGym.

    Raises:
        ValueError: for a split outside SPLITS or a start outside TASKS.
        TypeError: for an unknown option.
    """
    kwargs.pop("cfg", None)
    if kwargs:
        raise TypeError(f"unknown make_env options {sorted(kwargs)}")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if start is not None and start not in TASKS:
        raise ValueError(f"start must be None or one of {TASKS}, got {start!r}")
    tasks = TASKS if start is None else (start,)
    vector = gym.vector.AsyncVectorEnv if use_async_envs else gym.vector.SyncVectorEnv
    return {SUITE: {task: vector([_factory(split, task)] * n_envs) for task in tasks}}


def sim_settings(task, split="test", start=None, **kwargs):
    """Settings LeRobot reads for a suite before building it.

    Args:
        task: the suite name (LeRobot passes "clawgrab").
        split: as in make_env; unused here.
        start: as in make_env; unused here.
        **kwargs: other make_env options; unused here.

    Returns:
        dict with fps, control_mode, state_names, action_names, robot_type and features (the
        shapes of observation.image, observation.state and action).
    """
    return {
        "fps": 10,
        "control_mode": "delta",
        "state_names": list(STATE_NAMES),
        "action_names": list(ACTION_NAMES),
        "robot_type": "clawgrab",
        "features": {"observation.image": (IMG, IMG, 3), "observation.state": (len(STATE_NAMES),),
                     "action": (len(ACTION_NAMES),)},
    }

