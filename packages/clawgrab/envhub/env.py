"""ClawGrab-v6 for LeRobot EnvHub: lerobot-eval --env.type=envhub --env.hub_path=<this folder or repo>.

LeRobot 0.7.1 imports this file, calls make_env to get the per-env factories of each task, and
builds the envs itself (LocalVectorEnv, no autoreset). One suite, "clawgrab", has two tasks:
"reference" (every episode starts the claw at START) and "random" (a start drawn per episode).
lerobot-eval seeds env i of batch b with seed + b * n_envs + i, and that seed is the episode
index, so with --seed=0 the episodes run in the order of the published evaluation set.

Options (--env.make_env_kwargs): split ("test", "validation" or "train", default "test"), start
("reference" or "random"; None keeps both tasks) and drawing (default false; true adds a sharp
drawing as a second camera, for a person who watches, and leaves the camera image as it is). On
test and validation every reset needs a seed. On train a reset without a seed runs the next
index, which is what a lerobot rollout session needs, because it resets with seed=None.
"""

import gymnasium as gym

from clawgrab.constants import IMG
from clawgrab.drawing import SIZE
from clawgrab.gym_env import ACTION_NAMES, STATE_NAMES, ClawGrabGym

SUITE = "clawgrab"
TASKS = ("reference", "random")
SPLITS = ("test", "validation", "train")


def _factory(split, start, drawing):
    """A function that builds one ClawGrabGym; the physics waits for its first reset.

    Args:
        split: split that a reset seed selects.
        start: "reference" or "random".
        drawing: add the drawing as a second camera.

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
        return ClawGrabGym(split=split, start=start, drawing=drawing)
    return make


def make_env(n_envs=1, use_async_envs=False, split="test", start=None, drawing=False, **kwargs):
    """The vector envs of every task, as LeRobot EnvHub expects them.

    Args:
        n_envs: envs per vector env.
        use_async_envs: AsyncVectorEnv instead of SyncVectorEnv. LeRobot only reads the
            factories and runs async envs its own way, so this matters only outside LeRobot.
        split: split that a reset seed selects.
        start: "reference" or "random" to keep one task; None keeps both.
        drawing: add a sharp drawing for a person who watches, as the camera "drawing". LeRobot then
            names the camera image observation.images.image instead of observation.image.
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
    return {SUITE: {task: vector([_factory(split, task, drawing)] * n_envs) for task in tasks}}


def sim_settings(task, split="test", start=None, drawing=False, **kwargs):
    """Settings LeRobot reads for a suite before building it.

    Args:
        task: the suite name (LeRobot passes "clawgrab").
        split: as in make_env; unused here.
        start: as in make_env; unused here.
        drawing: as in make_env; adds the drawing and changes the image's name.
        **kwargs: other make_env options; unused here.

    Returns:
        dict with fps, control_mode, state_names, action_names, robot_type and features (the
        shapes of the images, observation.state and action).
    """
    images = {"observation.image": (IMG, IMG, 3)}
    if drawing:
        images = {"observation.images.image": (IMG, IMG, 3), "observation.images.drawing": (SIZE, SIZE, 3)}
    return {
        "fps": 10,
        "control_mode": "delta",
        "state_names": list(STATE_NAMES),
        "action_names": list(ACTION_NAMES),
        "robot_type": "clawgrab",
        "features": {**images, "observation.state": (len(STATE_NAMES),),
                     "action": (len(ACTION_NAMES),)},
    }

