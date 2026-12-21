"""Parity of the recorder and the Gymnasium env: the same episode gives the same fields and pixels."""

import numpy as np
import pytest

from clawgrab.gym_env import ClawGrabGym, episode_record, to_pixels
from clawgrab.layout import sample_episode
from clawgrab.record import rollout, to_uint8


@pytest.mark.parametrize("index,random_start", [(0, False), (5, False), (7, True)])
def test_rollout_and_gym_agree(index, random_start):
    """Replaying the recorded actions through ClawGrabGym gives the recorder's frames and record.

    Args:
        index: train episode index.
        random_start: start rule of the episode.
    """
    spec = sample_episode("train", index, random_start=random_start)
    (ep,) = rollout([spec], "expert", 0.0)
    env = ClawGrabGym(split="train", start="random" if random_start else "reference")
    obs, _ = env.reset(options={"split": "train", "index": index})
    assert env.spec_ == spec
    for t, frame in enumerate(ep.frames):
        assert np.array_equal(obs["pixels"], frame["observation.image"]), t
        assert np.array_equal(obs["agent_pos"], frame["observation.state"]), t
        assert env.task_description == frame["instruction"]
        obs, reward, terminated, truncated, _ = env.step(frame["action"])
        assert reward == frame["next.reward"][0] and terminated == frame["terminated"][0]
        assert truncated == frame["truncated"][0]
    assert terminated or truncated
    gym_record = episode_record(env.sim, env.spec_, env._start_square)
    shared = sorted(set(gym_record) & set(ep.record))
    assert len(shared) == len(gym_record) == 20
    assert {k: gym_record[k] for k in shared} == {k: ep.record[k] for k in shared}


def test_to_pixels_matches_to_uint8():
    """The env's to_pixels and the recorder's to_uint8 give the same bytes, including clipping and rounding."""
    rng = np.random.default_rng(0)
    images = rng.uniform(-0.2, 1.2, (4, 3, 64, 64)).astype(np.float32)
    images[0, 0, 0, :4] = [0.5 / 255, 1.5 / 255, 254.5 / 255, 1.0]
    a, b = to_pixels(images), to_uint8(images)
    assert a.dtype == b.dtype == np.uint8 and np.array_equal(a, b)
