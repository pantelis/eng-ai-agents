"""ClawGrab as a Gymnasium environment, one episode at a time, in the form LeRobot's sims read.

The observation is a dict with "pixels" (IMG x IMG x 3 uint8, height x width x channel) and
"agent_pos" (the 10 state values). LeRobot maps them to observation.image and
observation.state, the dataset's names. With drawing=True, "pixels" is a dict of that image
("image") and a sharp drawing for a person who watches ("drawing"). The instruction is the
attribute task_description, which LeRobot reads after every reset and step and passes to the
policy as the batch's "task".
The action is (dx, dz, grip), the dataset's "action".

The physics runs on the CPU and is built on the first reset, not in the constructor, so a
vector env can build its envs cheaply and LeRobot can rebuild them in its own process.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from clawgrab.constants import COLOR_NAMES, MAX_STEP, IMG, T_MAX, TEMPLATES
from clawgrab.drawing import SIZE, draw
from clawgrab.env import END_REASONS, ClawGrab
from clawgrab.evalsets import SIZES
from clawgrab.layout import layout_id, sample_episode

SCHEMA_VERSION = 1
STARTS = {"reference": False, "random": True, "reference_start": False, "random_start": True}
COUNTERS = ("misses", "slips", "drops", "wrong", "ever_closed", "first_close_step", "holding_at_end")
FINAL_INFO = ("delivered", "end_reason", "length") + COUNTERS
"""Scalar fields that info adds on the last step of an episode, besides is_success, split, index and layout_id."""
STATE_NAMES = ("claw_x", "claw_z", "closed", "held", "red_x", "red_z", "green_x", "green_z", "blue_x", "blue_z")
ACTION_NAMES = ("dx", "dz", "grip")


def instruction(spec):
    """The instruction of an episode, the same string as the dataset's task.

    Args:
        spec: the EpisodeSpec.

    Returns:
        the sentence, for example "grab the red square".
    """
    return TEMPLATES[spec.template].format(COLOR_NAMES[spec.target])


def start_name(start):
    """The test field value of a start rule.

    Args:
        start: "reference", "random", "reference_start" or "random_start".

    Returns:
        "reference_start" or "random_start".
    """
    if start not in STARTS:
        raise ValueError(f"unknown start {start!r}, expected one of {sorted(STARTS)}")
    return "random_start" if STARTS[start] else "reference_start"


def to_pixels(images):
    """Camera images as uint8 height x width x channel arrays, rounded as in the dataset.

    Args:
        images: float array (n, 3, IMG, IMG) with values in [0, 1].

    Returns:
        uint8 array (n, IMG, IMG, 3).
    """
    return np.rint(np.clip(images, 0, 1) * 255).astype(np.uint8).transpose(0, 2, 3, 1)


def episode_record(sim, spec, start_square, i=0):
    """The agreed per-episode fields of an ended episode, as the recorder writes them.

    Args:
        sim: the ClawGrab batch that ran the episode.
        spec: its EpisodeSpec.
        start_square: (x, z) of the named square after the reset.
        i: slot of the episode in sim.

    Returns:
        dict with schema_version, train_seed (None), episode, env_seed, layout_id, test,
        delivered, length, max_length, end_reason, misses, slips, drops, wrong, ever_closed,
        first_close_step (-1 when the claw never closed), holding_at_end, final_claw,
        start_square and final_square (x, z of the named square; x = -1 once delivered).
    """
    reason = str(sim.end_reason[i])
    return {
        "schema_version": SCHEMA_VERSION,
        "train_seed": None,
        "episode": spec.index,
        "env_seed": spec.seed,
        "layout_id": layout_id(spec),
        "test": "random_start" if spec.random_start else "reference_start",
        "delivered": reason == "delivered",
        "length": int(sim.t[i]),
        "max_length": T_MAX,
        "end_reason": reason,
        "misses": int(sim.misses[i]),
        "slips": int(sim.slips[i]),
        "drops": int(sim.drops[i]),
        "wrong": bool(sim.wrong[i]),
        "ever_closed": bool(sim.first_close[i] >= 0),
        "first_close_step": int(sim.first_close[i]),
        "holding_at_end": bool(sim.held[i] >= 0),
        "final_claw": [float(v) for v in sim.claw[i]],
        "start_square": [float(v) for v in start_square],
        "final_square": [float(v) for v in sim.goal()[i]],
    }


def metrics(record):
    """The numeric fields of an episode record, as LeRobot's per-step info["metrics"].

    LeRobot keeps the value of each metric at the episode's done step and writes it, as a
    float32, to its per-episode output. Only is_success and these metrics reach that output.
    The claw and square positions are not included; layout_id is found by joining
    (split, index) to eval/<split>.parquet.

    Args:
        record: dict from episode_record.

    Returns:
        dict of name to float: index (record["episode"]), length, the COUNTERS, delivered, and
        end_reason_code (0 delivered, 1 wrong_square, 2 time_limit, the index into END_REASONS).
    """
    out = {"index": float(record["episode"]), "length": float(record["length"])}
    out.update({name: float(record[name]) for name in COUNTERS})
    out["delivered"] = float(record["delivered"])
    out["end_reason_code"] = float(END_REASONS.index(record["end_reason"]))
    return out


class ClawGrabGym(gym.Env):
    """One ClawGrab episode at a time behind the Gymnasium API.

    reset(seed=k) runs episode k of the split and start given here (by default the test split
    from the reference start). reset(options={"split", "index", "start"}) runs exactly that
    episode, whatever seed is. reset() with neither is allowed only on the train split, where
    it runs the next index after the last one; on test and validation it raises ValueError.

    Args:
        split: split of the episodes that a seed selects, one of clawgrab.seeds.SPLITS.
        start: start rule that a seed selects, "reference" or "random".
        render_mode: None or "rgb_array" (render returns the last camera image).
        drawing: also return the drawing of clawgrab.drawing, as a second camera. The camera image,
            the physics and the scores are the same with and without it.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, split="test", start="reference", render_mode=None, drawing=False):
        """Declare the spaces; the simulator is built on the first reset.

        Args:
            split: split selected by a seed.
            start: start rule selected by a seed.
            render_mode: None or "rgb_array".
            drawing: also return the drawing, for a person who watches.

        Returns:
            None.
        """
        start_name(start)
        self.split, self.start, self.render_mode = split, start, render_mode
        self.drawing = drawing
        image = spaces.Box(0, 255, (IMG, IMG, 3), np.uint8)
        self.observation_space = spaces.Dict({
            "pixels": spaces.Dict({"image": image, "drawing": spaces.Box(0, 255, (SIZE, SIZE, 3), np.uint8)})
            if drawing else image,
            "agent_pos": spaces.Box(-np.inf, np.inf, (len(STATE_NAMES),), np.float32),
        })
        self.action_space = spaces.Box(np.array([-MAX_STEP, -MAX_STEP, 0.0], np.float32),
                                       np.array([MAX_STEP, MAX_STEP, 1.0], np.float32), dtype=np.float32)
        self._max_episode_steps = T_MAX
        self.sim = None
        self.spec_ = None
        self.task_description = ""
        self._index = -1
        self._image = None
        self._start_square = None

    def _observe(self):
        """Observation of the running episode.

        Args:
            None.

        Returns:
            dict with "pixels" uint8 (IMG, IMG, 3), or the dict of both pictures with drawing=True, and
            "agent_pos" float32 (10,).
        """
        images, _ = self.sim.observe()
        self._image = to_pixels(images)[0]
        pixels, state = self._image.copy(), self.sim.state()[0].copy()
        if self.drawing:
            pixels = {"image": pixels, "drawing": draw(state)}
        return {"pixels": pixels, "agent_pos": state}

    def _info(self):
        """Info fields known from the reset on: the episode's identity. All values are scalars.

        Args:
            None.

        Returns:
            dict with is_success (False), split, index (layout index within the split) and layout_id.
        """
        s = self.spec_
        return {"is_success": False, "split": s.split, "index": s.index, "layout_id": layout_id(s)}

    def reset(self, *, seed=None, options=None):
        """Start an episode: the one in options, else index seed, else the next index.

        For the validation and test splits the index must lie in the published evaluation set
        (0 <= index < evalsets.SIZES[split]); the train split takes any index from 0.

        Args:
            seed: layout index within self.split, from self.start; also seeds self.np_random.
            options: None or dict with "split", "index" and "start" ("reference" or "random").

        Returns:
            (observation, info), info as in _info.

        Raises:
            ValueError: for an index outside the split's evaluation set, an unknown start, or
                a reset without seed or index on the test or validation split.
        """
        super().reset(seed=seed)
        options = options or {}
        split = options.get("split", self.split)
        start = options.get("start", self.start)
        if "index" in options:
            index = int(options["index"])
        elif seed is not None:
            index = int(seed)
        else:
            if split in SIZES:
                raise ValueError(f"reset on the {split} split needs a seed or options['index']")
            index = self._index + 1
        if index < 0 or index >= SIZES.get(split, np.inf):
            raise ValueError(f"index {index} is outside the {split} evaluation set of {SIZES[split]} layouts"
                             if split in SIZES else f"index must be at least 0, got {index}")
        start_name(start)
        spec = sample_episode(split, index, random_start=STARTS[start])
        self._index, self.spec_ = index, spec
        if self.sim is None:
            self.sim = ClawGrab([spec], device="cpu")
        else:
            self.sim.specs[0] = spec
            self.sim.seeds[0] = np.uint64(spec.seed)
            self.sim.reset()
        self._start_square = self.sim.goal()[0].copy()
        self.task_description = instruction(spec)
        return self._observe(), self._info()

    def step(self, action):
        """Apply one action (dx, dz, grip) and advance the physics by one control step.

        Args:
            action: float array (3,).

        Returns:
            (observation, reward, terminated, truncated, info). reward is 1 on the step the named
            square is delivered. terminated is true on a delivery (named or wrong square),
            truncated at T_MAX without one. info holds is_success (true on the step the named
            square is delivered), split, index and layout_id; on the last step also the scalar
            FINAL_INFO fields, and info["metrics"] (see metrics), the one channel through
            which LeRobot passes them on.
        """
        if self.sim is None:
            raise RuntimeError("reset before step")
        action = np.asarray(action, np.float32).reshape(1, 3)
        res = self.sim.step(action)
        obs = self._observe()
        terminated, truncated = bool(res.terminated[0]), bool(res.truncated[0])
        info = self._info()
        info["is_success"] = bool(res.end_reason[0] == "delivered")
        if terminated or truncated:
            record = episode_record(self.sim, self.spec_, self._start_square)
            info.update({name: record[name] for name in FINAL_INFO})
            info["metrics"] = metrics(record)
        return obs, float(res.reward[0]), terminated, truncated, info

    def render(self):
        """The last camera image.

        Args:
            None.

        Returns:
            uint8 array (IMG, IMG, 3), or None before the first reset.
        """
        return None if self._image is None else self._image.copy()

    def close(self):
        """Drop the simulator.

        Args:
            None.

        Returns:
            None.
        """
        self.sim = None

