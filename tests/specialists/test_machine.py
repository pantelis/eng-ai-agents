"""The claw machine matches the pages, and its settings change what they say they change."""

import pathlib

import numpy as np
import pytest

from eng_ai_agents.specialists.clawgrab.expert import expert_action, from_tokens, to_tokens
from eng_ai_agents.specialists.clawgrab.machine import HALF, IMG, MAX_STEP, START, ClawGrab, Settings


DATA = pathlib.Path(__file__).parent / "data" / "page_reference.npz"


def test_usual_machine_matches_page():
    ref = np.load(DATA)
    env, rng = ClawGrab(16, seed=5, device="cpu"), np.random.default_rng(6)
    for k in range(60):
        img, text = env.observe()
        assert np.abs(img.astype(int) - ref["img"][k]).max() <= 1
        assert (text == ref["text"][k]).all()
        reward, _ = env.step(from_tokens(to_tokens(expert_action(env, rng))))
        np.testing.assert_allclose(env.claw, ref["claw"][k], atol=1e-6)
        np.testing.assert_allclose(env.sq, ref["sq"][k], atol=1e-5)
        assert (reward == ref["reward"][k]).all()
    assert ref["reward"].sum() > 0


@pytest.mark.parametrize("u", [-1.0, 1.0])
def test_image_matches_physics(u):
    env = ClawGrab(4, seed=0, settings=Settings(size=(u, u)), device="cpu")
    np.testing.assert_allclose(env.half, HALF * (1 + 0.25 * u), atol=1e-6)
    scale, body = env.model.shape_scale.numpy(), env.model.shape_body.numpy()
    np.testing.assert_allclose(scale[body >= 0], HALF * (1 + 0.25 * u), atol=1e-6)
    img, _ = env.observe()
    row = img[0, :, IMG - 3]  # a row of pixels through the squares on the floor
    colored = ((row.max(0).astype(int) - row.min(0)) > 60).sum()
    assert abs(colored / 3 - 2 * env.half[0] * IMG) <= 1


def test_random_start_survives_reset():
    env = ClawGrab(64, seed=0, settings=Settings(position=(1, 1)), device="cpu")
    for _ in range(3):
        env.reset(np.ones(64, bool))
        assert (np.abs(env.claw - START).max(1) > 0.05).sum() >= 60


def test_usual_share_keeps_the_usual_start():
    env = ClawGrab(400, seed=0, settings=Settings(position=(1, 1), usual_share=0.25), device="cpu")
    assert 70 <= (env.claw == START).all(1).sum() <= 130


def test_stacked_puts_the_named_square_on_another():
    env = ClawGrab(50, seed=0, settings=Settings(position=(1, 1), stacked=1.0), device="cpu")
    np.testing.assert_allclose(env.goal()[:, 1], 2 * env.half, atol=0.01)


def test_fixed_change_is_the_same_everywhere():
    env = ClawGrab(32, seed=0, settings=Settings(light=(-0.7, -0.7)), device="cpu")
    first = env.observe()[0][:, :, 0, -1]  # a corner pixel of the wall
    env.reset(np.ones(32, bool))
    assert (first == first[0]).all()
    assert (env.observe()[0][:, :, 0, -1] == first).all()
    assert first.max() < 160  # the usual wall is 219


def test_group_shares_machine():
    every = {"light": (-1, 1), "size": (-1, 1), "position": (0, 1), "dynamics": (0, 1)}
    env = ClawGrab(32, seed=0, settings=Settings(stacked=0.3, **every), group=4, device="cpu")
    for value in (
        env.sq,
        env.claw,
        env.target,
        env.template,
        env.light.cpu().numpy(),
        env.half,
        env.slip,
        env.gain,
        env.lag,
    ):
        by_group = np.asarray(value).reshape(8, 4, -1)
        assert (by_group == by_group[:, :1]).all()
        assert (by_group[0] != by_group[1:]).any()


def test_groups_reset_together():
    env = ClawGrab(8, group=4, device="cpu")
    with pytest.raises(ValueError, match="group"):
        env.reset(np.arange(8) < 2)
    with pytest.raises(ValueError, match="multiple"):
        ClawGrab(9, group=4, device="cpu")


@pytest.mark.parametrize(
    "bad", [{"light": (0.5, -0.5)}, {"position": (0, 2)}, {"position": (-1, 1)}, {"stacked": 1.5}, {"size": (-4, 0)}]
)
def test_settings_reject_bad_range(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        Settings(**bad)


def test_dynamics_start_again_with_the_episode():
    env = ClawGrab(4, settings=Settings(dynamics=(1, 1)), device="cpu")
    env.step(np.tile(np.float32([MAX_STEP, 0, 0]), (4, 1)))
    assert (env.claw[:, 0] - START[0] < MAX_STEP).all()
    env.reset(np.ones(4, bool))
    env.step(np.zeros((4, 3), np.float32))
    np.testing.assert_allclose(env.claw, np.tile(START, (4, 1)), atol=1e-6)
