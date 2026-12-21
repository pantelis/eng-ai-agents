"""Tests of the v6 environment: faithfulness to v5 and independence of episodes in a batch.

The tests run on the CPU by default, the device the v5 golden fixture was made on. Set
CLAWGRAB_TEST_DEVICE=cuda to run them on the GPU instead.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from clawgrab.constants import CHUTE_X, MAX_STEP, SIDE, START, T_MAX, TEXT_TABLE
from clawgrab.env import ClawGrab, StepResult
from clawgrab.layout import EpisodeSpec, layout_id, sample_episode
from clawgrab.seeds import episode_seed

DEVICE = os.environ.get("CLAWGRAB_TEST_DEVICE", "cpu")
GOLDEN = Path(__file__).parent / "fixtures" / "v5_golden.npz"


def forced(seed, step, kind):
    """Forced draws of the v5 fixture: every catch succeeds and no slip happens.

    Args:
        seed: uint64 array (n,) of episode seeds.
        step: int array (n,) of step numbers.
        kind: "catch" or "slip".

    Returns:
        float64 array (n,): 0.0 for catch draws, 1 - 1e-12 for slip draws.
    """
    n = np.shape(seed)[0]
    return np.zeros(n) if kind == "catch" else np.full(n, 1.0 - 1e-12)


@pytest.fixture
def golden():
    """The v5 golden fixture.

    Args:
        None.

    Returns:
        the loaded npz as a dict of arrays.
    """
    return dict(np.load(GOLDEN))


def spec(square_x, target, template=0, index=0, start=START):
    """An EpisodeSpec with a hand-made layout.

    Args:
        square_x: x positions of the three squares.
        target: index of the named square.
        template: index of the sentence form.
        index: episode index, which sets the seed.
        start: claw start position (x, z).

    Returns:
        the EpisodeSpec, in the test split.
    """
    return EpisodeSpec("test", index, int(episode_seed("test", index)), tuple(float(v) for v in square_x),
                       int(target), int(template), tuple(float(v) for v in start), False)


def drive(env, k, aim=None, open_at=None):
    """Scripted controller that grabs square k of every environment and carries it to the chute.

    Args:
        env: the ClawGrab batch.
        k: int array (n,), the square each environment goes for.
        aim: float array (n,), offset of the aim point from the square center; zero by default.
        open_at: float array (n,) or None; when given, a claw that carries its square at height opens
            once x falls below this value. CHUTE_X - 0.05 or more delivers into the chute.

    Returns:
        float array (n, 3) of actions (dx, dz, grip).
    """
    n = env.n
    aim = np.zeros(n) if aim is None else aim
    open_at = np.full(n, CHUTE_X - 0.05) if open_at is None else open_at
    a = np.zeros((n, 3), np.float32)
    x, z = env.claw[:, 0], env.claw[:, 1]
    g = env.sq[np.arange(n), k]
    held = env.held >= 0
    up = held & (z < 0.75)
    a[up, 1] = MAX_STEP; a[up, 2] = 1
    go = held & ~up & (x >= open_at)
    a[go, 0] = -MAX_STEP; a[go, 2] = 1
    missed = ~held & env.closed
    a[missed, 1] = MAX_STEP
    ready = ~held & ~env.closed
    tx = g[:, 0] + aim
    far = ready & (np.abs(tx - x) > 0.01)
    a[far, 0] = np.clip(tx - x, -MAX_STEP, MAX_STEP)[far]
    a[far, 1] = np.clip(0.6 - z, -MAX_STEP, MAX_STEP)[far]
    top = g[:, 1] + SIDE
    near = ready & ~far
    a[near, 1] = np.clip(top - z, -MAX_STEP, MAX_STEP)[near]
    a[near & (z - top < 0.02), 2] = 1
    return a


def rollout(env, policy, steps=T_MAX):
    """Run a policy and record what the environment shows at every step.

    Args:
        env: the ClawGrab batch.
        policy: function of env that returns actions (n, 3).
        steps: number of steps.

    Returns:
        dict of arrays: images (steps + 1, n, 3, IMG, IMG), state (steps + 1, n, 10),
        reward (steps, n), done (steps, n), end_reason (n,) at the end, and the counters.
    """
    images, states, rewards, dones = [env.observe()[0]], [env.state()], [], []
    for _ in range(steps):
        res = env.step(policy(env))
        images.append(env.observe()[0]); states.append(env.state())
        rewards.append(res.reward); dones.append(res.done)
    return dict(images=np.array(images), state=np.array(states), reward=np.array(rewards), done=np.array(dones),
                end_reason=res.end_reason.copy(), misses=env.misses.copy(), slips=env.slips.copy(),
                drops=env.drops.copy(), wrong=env.wrong.copy(), first_close=env.first_close.copy())


def test_matches_v5_physics_and_images(golden, monkeypatch):
    """Replaying the v5 expert's actions with forced draws gives the v5 images, claw paths and rewards."""
    monkeypatch.setattr(ClawGrab, "_draw", staticmethod(forced))
    n = len(golden["target"])
    specs = [spec(golden["square_x"][i], golden["target"][i], golden["template"][i], index=i) for i in range(n)]
    env = ClawGrab(specs, device=DEVICE)
    end = np.argmax(golden["done"], 0)                       # step of the delivery in v5
    assert golden["reward"][end, np.arange(n)].tolist() == [1.0] * n
    img, _ = env.observe()
    np.testing.assert_allclose(img, golden["images"][0], atol=1e-6)
    for t, a in enumerate(golden["actions"]):
        live = t <= end                                      # v6 freezes an episode once it ends
        res = env.step(a)
        img, _ = env.observe()
        np.testing.assert_allclose(img[live], golden["images"][t + 1][live], atol=1e-6, err_msg=f"step {t}")
        np.testing.assert_allclose(env.claw[live], golden["claw"][t + 1][live], atol=1e-6)
        np.testing.assert_allclose(env.sq[live], golden["sq"][t + 1][live], atol=1e-6)
        np.testing.assert_array_equal(res.reward[live], golden["reward"][t][live])
        np.testing.assert_array_equal(res.done[live], golden["done"][t][live])
    assert list(res.end_reason) == ["delivered"] * n
    assert res.terminated.all() and not res.truncated.any()


def test_episode_alone_equals_episode_in_batch():
    """An episode run alone and the same episode run in a batch of five give the same trajectory."""
    specs = [sample_episode("validation", i) for i in range(5)]
    aim = np.array([0.03, 0.02, 0.035, 0.0, 0.025])          # off-center aims, so catches can miss
    batch = rollout(ClawGrab(specs, device=DEVICE), lambda e: drive(e, e.target, aim))
    for i in (0, 2, 4):
        alone = rollout(ClawGrab([specs[i]], device=DEVICE), lambda e: drive(e, e.target, aim[i:i + 1]))
        np.testing.assert_array_equal(alone["images"][:, 0], batch["images"][:, i])
        np.testing.assert_allclose(alone["state"][:, 0], batch["state"][:, i], atol=1e-6)
        np.testing.assert_array_equal(alone["reward"][:, 0], batch["reward"][:, i])
        for key in ("end_reason", "misses", "slips", "drops", "wrong", "first_close"):
            assert alone[key][0] == batch[key][i], key
    assert batch["misses"].sum() > 0                         # the draws were exercised


def test_finished_episode_does_not_affect_others():
    """Ending episode 0 early leaves the other episodes unchanged, and freezes episode 0."""
    specs = [sample_episode("validation", i) for i in range(10, 13)]
    aim = np.array([0.0, 0.03, 0.02])
    normal = rollout(ClawGrab(specs, device=DEVICE), lambda e: drive(e, e.target, aim))
    other = (np.array([s.target for s in specs]) + 1) % 3
    early_env = ClawGrab(specs, device=DEVICE)
    early = rollout(early_env, lambda e: drive(e, np.where(np.arange(3) == 0, other, e.target), aim))
    assert early["end_reason"][0] == "wrong_square"
    np.testing.assert_array_equal(early["images"][:, 1:], normal["images"][:, 1:])
    np.testing.assert_allclose(early["state"][:, 1:], normal["state"][:, 1:], atol=1e-6)
    end = int(np.argmax(early["done"][:, 0]))
    assert end < T_MAX - 5
    frozen = early["state"][end + 1:, 0]                    # state after the end step, one row per step
    np.testing.assert_allclose(frozen, np.broadcast_to(frozen[0], frozen.shape), atol=1e-6)
    assert early_env.t[0] == end + 1                          # the clock of a finished episode stops


def test_wrong_square_ends_with_zero_reward():
    """Delivering a square other than the named one ends the episode, terminated, with reward 0."""
    env = ClawGrab([spec((0.3, 0.55, 0.8), target=2)], device=DEVICE)
    env._draw = staticmethod(forced)
    out = rollout(env, lambda e: drive(e, np.array([0])))
    assert out["end_reason"][0] == "wrong_square"
    assert out["reward"].sum() == 0
    assert out["wrong"][0]
    end = int(np.argmax(out["done"][:, 0]))
    res_term = env.step(np.zeros((1, 3), np.float32))
    assert res_term.terminated[0] and not res_term.truncated[0] and res_term.reward[0] == 0
    assert end < T_MAX - 1


def test_drop_outside_chute_continues():
    """Opening the claw over the floor drops the square and the episode goes on."""
    env = ClawGrab([spec((0.3, 0.55, 0.8), target=1)], device=DEVICE)
    env._draw = staticmethod(forced)
    reasons = []
    for _ in range(T_MAX):
        res = env.step(drive(env, env.target, open_at=np.array([0.45])))
        reasons.append(res.end_reason[0])
        if env.drops[0] > 0:
            break
    assert env.drops[0] == 1 and env.held[0] == -1
    assert not res.done[0] and res.end_reason[0] == ""
    for _ in range(10):
        res = env.step(np.zeros((1, 3), np.float32))
    assert not res.done[0]
    assert abs(env.sq[0, 1, 1]) < 0.01                       # the square fell to the floor


def test_timeout_is_truncated_not_terminated():
    """An episode that runs out of steps is truncated, with end reason time_limit."""
    env = ClawGrab([sample_episode("test", 3)], device=DEVICE)
    for t in range(T_MAX):
        res = env.step(np.zeros((1, 3), np.float32))
        assert isinstance(res, StepResult)
        if t < T_MAX - 1:
            assert not res.done[0] and res.end_reason[0] == ""
    assert res.truncated[0] and not res.terminated[0] and res.done[0]
    assert res.end_reason[0] == "time_limit" and res.reward[0] == 0
    assert env.first_close[0] == -1


def test_layout_id_equal_iff_layout_equal():
    """Two specs share a layout id exactly when their layouts are equal."""
    specs = [sample_episode("test", i) for i in range(300)] + [sample_episode("test", i, True) for i in range(300)]
    keys = [(tuple(np.round(s.square_x, 6)), s.target, s.template, tuple(np.round(s.start, 6))) for s in specs]
    ids = [layout_id(s) for s in specs]
    assert all(len(i) == 12 and int(i, 16) >= 0 for i in ids)
    for a in range(len(specs)):
        for b in range(a + 1, len(specs)):
            assert (ids[a] == ids[b]) == (keys[a] == keys[b])
    s = specs[0]
    same = EpisodeSpec("train", 99, 1, s.square_x, s.target, s.template, s.start, s.random_start)
    assert layout_id(same) == layout_id(s)                   # split, index and seed are not part of the layout
    for change in (dict(target=(s.target + 1) % 3), dict(template=(s.template + 1) % 3),
                   dict(start=(s.start[0] + 0.01, s.start[1])),
                   dict(square_x=(s.square_x[0] + 1e-5,) + s.square_x[1:])):
        moved = EpisodeSpec(**{**s.__dict__, **change})
        assert layout_id(moved) != layout_id(s), change


def test_random_start_keeps_the_layout():
    """The random-start episode of an index has the squares, target and template of the reference one."""
    for i in range(500):
        ref, rnd = sample_episode("test", i, False), sample_episode("test", i, True)
        assert rnd.square_x == ref.square_x and rnd.target == ref.target and rnd.template == ref.template, i
        assert rnd.start != ref.start and rnd.random_start and not ref.random_start, i
        assert layout_id(rnd) != layout_id(ref), i


def test_layouts_do_not_depend_on_batch_size():
    """The first 10 episodes look the same in batches of 10, 500 and 1000, and match their specs."""
    specs = [sample_episode("test", i) for i in range(1000)]
    small = ClawGrab(specs[:10], device=DEVICE)
    img10, text10 = small.observe()
    st10 = small.state()
    for n in (500, 1000):
        env = ClawGrab(specs[:n], device=DEVICE)
        img, text = env.observe()
        np.testing.assert_array_equal(img[:10], img10)
        np.testing.assert_array_equal(text[:10], text10)
        np.testing.assert_array_equal(env.state()[:10], st10)
    for i in range(10):
        direct = sample_episode("test", i)
        assert direct == specs[i]
        np.testing.assert_allclose(st10[i, 4::2], np.float32(direct.square_x), atol=1e-6)
        np.testing.assert_allclose(st10[i, 5::2], 0.0, atol=1e-6)
        np.testing.assert_allclose(st10[i, :2], START)
        np.testing.assert_array_equal(text10[i], TEXT_TABLE[direct.target, direct.template])


def _expert_actions(sim, slots):
    """Run the scripted expert with bins until the given slots have ended, keeping their actions.

    Args:
        sim: a ClawGrab batch, freshly built or reset.
        slots: slot indices whose actions are kept.

    Returns:
        dict of slot to the list of its actions (float32 arrays (3,)), one per step it was running.
    """
    from clawgrab.expert import expert_action, from_tokens, to_tokens

    out = {i: [] for i in slots}
    for _ in range(T_MAX + 1):
        if sim.done[slots].all():
            break
        a = from_tokens(to_tokens(expert_action(sim)))
        for i in slots:
            if not sim.done[i]:
                out[i].append(a[i].copy())
        sim.step(a)
    return out


@pytest.mark.parametrize("masked", [False, True])
def test_reset_clears_the_expert_aim(masked):
    """After reset, the same specs give the expert's actions of a fresh simulator, also when the
    expert missed and re-aimed in the earlier run or ended with an aim set."""
    specs = [sample_episode("train", i) for i in range(16)]
    sim = ClawGrab(specs, device="cpu")
    fresh = _expert_actions(sim, list(range(16)))
    stale = np.flatnonzero(~np.isnan(sim.aim))
    assert sim.misses.max() > 0 and len(stale) > 0          # the case the fix is about
    slots = list(stale) if masked else list(range(16))
    if masked:
        mask = np.zeros(16, bool)
        mask[slots] = True
        sim.reset(mask)
    else:
        sim.reset()
    assert np.isnan(sim.aim[slots]).all()
    again = _expert_actions(sim, slots)
    for i in slots:
        assert len(again[i]) == len(fresh[i]) and all(np.array_equal(a, b) for a, b in zip(again[i], fresh[i])), i


def hold_then_release(env):
    """Grab the named square, lift it to 0.75 and hold it there, opening the claw on the last step.

    Args:
        env: the ClawGrab batch.

    Returns:
        float array (n, 3) of actions (dx, dz, grip).
    """
    a = drive(env, env.target)
    lifted = (env.held >= 0) & (env.claw[:, 1] >= 0.75)
    a[lifted] = (0.0, 0.0, 1.0)
    a[lifted & (env.t == T_MAX - 1), 2] = 0.0
    return a


def test_ended_episode_stays_frozen_while_a_square_falls():
    """A slot that ends with a released square in the air keeps its state and image on later steps,
    and a slot restarted beside it steps exactly as the same episode alone."""
    falls, other = spec((0.3, 0.55, 0.8), target=1, index=0), spec((0.35, 0.6, 0.85), target=2, index=1)
    env = ClawGrab([falls, other], device=DEVICE)
    env._draw = staticmethod(forced)
    restart = 30
    for t in range(T_MAX):
        env.step(hold_then_release(env))
        if t == restart - 1:
            env.reset(np.array([False, True]))
    assert env.end_reason[0] == "time_limit" and env.held[0] == -1 and not env.done[1]
    assert env.state()[0, 7] > 0.3                                   # square 1 (z at index 7) is still high in the air
    state0, image0 = env.state()[0].copy(), env.observe()[0][0].copy()
    alone = ClawGrab([other], device=DEVICE)
    alone._draw = staticmethod(forced)
    ref = rollout(alone, hold_then_release, steps=T_MAX)
    # step the batch on: slot 0 must not change, slot 1 must follow the run of its episode alone
    states, images = [], []
    for _ in range(T_MAX - restart):
        env.step(hold_then_release(env))
        states.append(env.state()[1].copy()); images.append(env.observe()[0][1].copy())
        assert np.array_equal(env.state()[0], state0)
        assert np.array_equal(env.observe()[0][0], image0)
    k = T_MAX - restart
    assert np.array_equal(np.array(states), ref["state"][restart + 1:restart + 1 + k, 0])
    assert np.array_equal(np.array(images), ref["images"][restart + 1:restart + 1 + k, 0])
