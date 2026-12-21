"""Tests of the Gymnasium interface of ClawGrab."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from clawgrab.constants import COLOR_NAMES, IMG, T_MAX, TEMPLATES
from clawgrab.env import END_REASONS, ClawGrab
from clawgrab.evalsets import eval_set
from clawgrab.expert import expert_action, from_tokens, to_tokens
from clawgrab.gym_env import FINAL_INFO, ClawGrabGym, instruction
from clawgrab.layout import layout_id, sample_episode


def expert_bins(sim):
    """Scripted expert action, rounded to the token bins.

    Args:
        sim: a ClawGrab batch.

    Returns:
        float32 array (sim.n, 3) of (dx, dz, grip).
    """
    return from_tokens(to_tokens(expert_action(sim)))


def gym_rollout(env, options):
    """Run the scripted expert with bins through the Gymnasium interface for one episode.

    Args:
        env: a ClawGrabGym.
        options: reset options {"split", "index", "start"}.

    Returns:
        (infos, steps): the info of every step and the number of steps taken.
    """
    env.reset(options=options)
    infos = []
    for _ in range(T_MAX + 1):
        action = expert_bins(env.sim)[0]
        _, _, terminated, truncated, info = env.step(action)
        infos.append(info)
        if terminated or truncated:
            break
    return infos, len(infos)


def test_check_env_passes():
    """gymnasium's checker accepts the environment."""
    env = ClawGrabGym(split="train")      # check_env calls reset() without a seed, allowed only on train
    check_env(env, skip_render_check=True)
    env.close()


def test_spaces_and_observation():
    """pixels is (64, 64, 3) uint8 HWC, agent_pos is (10,) float32, the action is a 1-D Box of 3."""
    env = ClawGrabGym()
    obs, info = env.reset(seed=3)
    assert obs["pixels"].shape == (IMG, IMG, 3) and obs["pixels"].dtype == np.uint8
    assert obs["agent_pos"].shape == (10,) and obs["agent_pos"].dtype == np.float32
    assert env.action_space.shape == (3,) and env.action_space.dtype == np.float32
    spec = sample_episode("test", 3)
    assert env.task_description == instruction(spec)
    assert env.task_description == TEMPLATES[spec.template].format(COLOR_NAMES[spec.target])
    assert info["layout_id"] == layout_id(spec)
    assert env.sim.device == "cpu"


def test_physics_created_on_first_reset():
    """The constructor builds no simulator; the first reset does."""
    env = ClawGrabGym()
    assert env.sim is None
    env.reset(seed=0)
    assert env.sim is not None


def test_reset_options_twice_identical():
    """Two resets with the same options give identical observations."""
    env = ClawGrabGym()
    opts = {"split": "validation", "index": 7, "start": "random"}
    a, _ = env.reset(options=opts)
    env.step(np.array([0.05, -0.05, 0.0], np.float32))
    b, _ = env.reset(options=opts)
    assert np.array_equal(a["pixels"], b["pixels"])
    assert np.array_equal(a["agent_pos"], b["agent_pos"])


def test_seed_alone_is_test_reference_start():
    """reset(seed=k) runs test episode k from the reference start."""
    env = ClawGrabGym()
    _, info = env.reset(seed=11)
    assert info["layout_id"] == layout_id(sample_episode("test", 11, random_start=False))
    assert (info["split"], info["index"]) == ("test", 11)


@pytest.mark.parametrize("split,bad", [("test", 500), ("validation", 200), ("test", -1)])
def test_index_outside_eval_set_raises(split, bad):
    """A seed or index outside the split's published evaluation set raises ValueError."""
    env = ClawGrabGym(split=split)
    if bad >= 0:
        with pytest.raises(ValueError):
            env.reset(seed=bad)
    with pytest.raises(ValueError):
        env.reset(options={"split": split, "index": bad})
    env.reset(seed=(199 if split == "validation" else 499))


@pytest.mark.parametrize("start", ["reference", "random"])
def test_expert_matches_clawgrab(start):
    """The scripted expert gives the same episodes through the Gymnasium interface as through ClawGrab.

    One Gymnasium env runs eight episodes in a row, so reusing its simulator is also checked.
    """
    n = 8
    specs = eval_set("test", n)
    specs = specs[:n] if start == "reference" else specs[n:]
    sim = ClawGrab(specs, device="cpu")
    for _ in range(T_MAX + 1):
        if sim.done.all():
            break
        sim.step(expert_bins(sim))
    env = ClawGrabGym()
    delivered = []
    for i, spec in enumerate(specs):
        infos, steps = gym_rollout(env, {"split": "test", "index": i, "start": start})
        last = infos[-1]
        assert last["layout_id"] == layout_id(spec)
        assert last["end_reason"] == sim.end_reason[i]
        assert steps == sim.t[i] == last["length"]
        for name in ("misses", "slips", "drops"):
            assert last[name] == sim.__dict__[name][i], name
        assert last["first_close_step"] == sim.first_close[i]
        assert np.array_equal(env.sim.claw[0], sim.claw[i])
        delivered.append(last["delivered"])
    assert any(delivered)


def test_is_success_exactly_on_delivered():
    """info["is_success"] is true on the last step of delivered episodes only, false everywhere else."""
    env = ClawGrabGym()
    reasons = set()
    for i in range(12):
        infos, _ = gym_rollout(env, {"split": "test", "index": i, "start": "reference"})
        last = infos[-1]
        reasons.add(last["end_reason"])
        assert last["is_success"] == (last["end_reason"] == "delivered") == last["delivered"]
        assert not any(info["is_success"] for info in infos[:-1])
        assert set(last) == {"is_success", "split", "index", "layout_id", "metrics", *FINAL_INFO}
        assert all(np.isscalar(v) for k, v in last.items() if k != "metrics")
        assert last["metrics"] == {"index": float(i), "length": float(last["length"]),
                                   **{k: float(last[k]) for k in FINAL_INFO if k not in ("end_reason", "length")},
                                   "end_reason_code": float(END_REASONS.index(last["end_reason"]))}
    assert "delivered" in reasons and len(reasons) > 1


def test_truncated_at_t_max():
    """A claw that never acts is truncated at T_MAX with end_reason time_limit."""
    env = ClawGrabGym()
    env.reset(seed=0)
    for t in range(T_MAX):
        _, reward, terminated, truncated, info = env.step(np.zeros(3, np.float32))
        assert not terminated
        assert truncated == (t == T_MAX - 1)
    assert info["end_reason"] == "time_limit" and not info["is_success"]


@pytest.mark.parametrize("split", ["test", "validation"])
def test_reset_without_seed_raises_on_eval_splits(split):
    """reset() with neither seed nor index raises on test and validation; train runs the next index."""
    with pytest.raises(ValueError):
        ClawGrabGym(split=split).reset()
    env = ClawGrabGym(split="train")
    env.reset(seed=4)
    _, info = env.reset()
    assert info["index"] == 5
