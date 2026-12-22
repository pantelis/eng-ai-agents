"""Tests of the drawing for people, and that it changes nothing that a policy or a score sees."""

import numpy as np
import pytest
from clawgrab.constants import HALF, SIDE, T_MAX
from clawgrab.drawing import BAR, SIZE, claw_parts, draw
from clawgrab.gym_env import ClawGrabGym
from gymnasium.utils.env_checker import check_env
from test_envhub import ENVHUB, load_env_module
from test_gym_env import expert_bins


def state(claw_x=0.5, claw_z=0.6, closed=0.0, green_x=0.8, green_z=0.0, held=-1.0):
    """State values with a red square on the floor, a green one where asked, and blue delivered."""
    return np.array([claw_x, claw_z, closed, held, 0.3, 0.0, green_x, green_z, -1.0, 0.0], np.float32)


def holding(offset):
    """State values of a claw that holds the green square, caught offset from its center."""
    return state(closed=1.0, green_x=0.5 - offset, green_z=0.6 - SIDE, held=1.0)


def opening(values):
    """Free width between the fingers."""
    _, _, left, right = claw_parts(values)
    return right[0] - left[1]


@pytest.mark.parametrize("values", [state(), state(closed=1.0), holding(0.0), holding(0.024), holding(-0.0357)])
def test_the_cable_is_midway_between_the_fingers(values):
    """The cable, the palm and the pair of fingers share one middle."""
    cable, palm, left, right = claw_parts(values)
    middle = (cable[0] + cable[1]) / 2
    assert (left[0] + right[1]) / 2 == pytest.approx(middle)
    assert (palm[0] + palm[1]) / 2 == pytest.approx(middle)


@pytest.mark.parametrize("offset", [0.0, 0.024, -0.024, 0.0357])
def test_a_closed_claw_fits_tightly_around_the_square_it_holds(offset):
    """No gap is left between the fingers and a held square, however it was caught."""
    values = holding(offset)
    assert opening(values) == pytest.approx(SIDE)
    row = draw(values, size=640)[round((1 - 0.6 + HALF) * 640)]  # through the fingers and the square
    green = np.flatnonzero((row == (0, 158, 115)).all(1))
    dark = np.flatnonzero((row < 60).all(1))
    assert green[0] + green[-1] == dark[0] + dark[-1] == 639  # both centered on the cable
    assert dark[-1] - dark[0] + 1 - len(green) - len(dark) <= 2  # only the blended pixel on each side


def test_a_claw_that_missed_is_shut():
    """Without a held square the closed fingers are closer together than a square is wide."""
    assert opening(state(closed=1.0)) < SIDE < opening(state())


def test_a_delivered_square_is_not_drawn():
    """Red is on the floor and blue is gone."""
    colors = {tuple(c) for c in draw(state()).reshape(-1, 3).tolist()}
    assert (213, 94, 0) in colors and (0, 114, 178) not in colors


def test_check_env_passes_with_the_drawing():
    """gymnasium's checker accepts the environment with both pictures."""
    env = ClawGrabGym(split="train", drawing=True)
    check_env(env, skip_render_check=True)
    env.close()


@pytest.mark.parametrize("index", [0, 1, 2])
def test_an_episode_is_the_same_with_and_without_the_drawing(index):
    """Camera image, state, reward and info of a whole expert episode do not depend on the option."""
    plain, both = ClawGrabGym(), ClawGrabGym(drawing=True)
    (a, info_a), (b, info_b) = plain.reset(seed=index), both.reset(seed=index)
    assert info_a == info_b
    for _ in range(T_MAX):
        assert np.array_equal(a["pixels"], b["pixels"]["image"])
        assert np.array_equal(a["agent_pos"], b["agent_pos"])
        assert np.array_equal(b["pixels"]["drawing"], draw(b["agent_pos"]))
        assert np.array_equal(plain.render(), both.render())
        action = expert_bins(plain.sim)[0]
        (a, *rest_a), (b, *rest_b) = plain.step(action), both.step(action)
        assert rest_a == rest_b
        if rest_a[1] or rest_a[2]:
            break
    assert rest_a[1] or rest_a[2]


def test_lerobot_serves_the_drawing_as_a_second_camera():
    """With the option lerobot offers both cameras, as sim_settings says; without it, only the image."""
    from lerobot.envs import make_env
    from lerobot.envs.configs import HubEnvConfig

    options = {"split": "train", "start": "reference", "drawing": True}
    cfg = HubEnvConfig(hub_path=str(ENVHUB), trust_remote_code=True, make_env_kwargs=options)
    vec = make_env(cfg, n_envs=1)["clawgrab"]["reference"]
    obs, _ = vec.reset()
    stated = load_env_module().sim_settings("clawgrab", **options)["features"]
    assert {k: v.shape[1:] for k, v in obs.items()} == {k: v for k, v in stated.items() if k != "action"}
    assert obs["observation.images.drawing"].shape == (1, SIZE, SIZE, 3)
    vec.close()
