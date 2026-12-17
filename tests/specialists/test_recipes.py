"""Recipes leave their start alone, count what they spend, and stay within their budget."""

import numpy as np
import pytest
import torch

from eng_ai_agents.specialists.clawgrab.expert import MAX_STEP, from_tokens
from eng_ai_agents.specialists.clawgrab.machine import T_MAX, USUAL, ClawGrab, Settings
from eng_ai_agents.specialists.clawgrab.pico_c import PicoC, PicoVLAC, actions_to_env
from eng_ai_agents.specialists.clawgrab.pico_d import PicoD, PicoVLAD
from eng_ai_agents.specialists.clawgrab.recipes import (
    SMALLEST_BATCH,
    chunks,
    clone,
    collect,
    dagger,
    grpo,
    labels,
    ppo,
)


def pico_d():
    torch.manual_seed(0)
    return PicoD(PicoVLAD(d=16, layers=1, heads=2))


def pico_c():
    torch.manual_seed(0)
    return PicoC(PicoVLAC(d=16, layers=1, heads=2, d_act=16, act_layers=1, act_heads=2))


@pytest.fixture(scope="module")
def data():
    return collect(USUAL, steps=1500, seed=0, keep_failures=True, device="cpu")


RECIPES = {
    "clone d": (pico_d, lambda s, d: clone(s, [d], steps=20)),
    "clone c": (pico_c, lambda s, d: clone(s, [d], steps=20)),
    "dagger": (pico_d, lambda s, _: dagger(s, USUAL, sim_steps=1500, rounds=2, steps=5, device="cpu")),
    "ppo": (pico_d, lambda s, _: ppo(s, USUAL, sim_steps=300, n_envs=4, horizon=16, critic_warmup=1, device="cpu")),
    "grpo": (pico_d, lambda s, _: grpo(s, USUAL, sim_steps=600, n_envs=4, group=2, device="cpu")),
}
COST = {
    "clone d": (20, 0, 0),
    "clone c": (20, 0, 0),
    "dagger": (10, 800, 1500),
    "ppo": (0, 256, 256),
    "grpo": (0, 100, 600),
}


@pytest.mark.parametrize("name", RECIPES)
def test_start_is_unchanged_and_costs_are_counted(name, data):
    make, recipe = RECIPES[name]
    start = make()
    before = {k: v.clone() for k, v in start.model.state_dict().items()}
    out = recipe(start, data)
    assert all(torch.equal(v, before[k]) for k, v in start.model.state_dict().items())
    changed = [k for k, v in out.specialist.model.state_dict().items() if not torch.equal(v, before[k])]
    assert changed or name == "grpo"  # an untrained policy delivers nothing, so GRPO has no gradient
    gradient, low, high = COST[name]
    assert out.gradient_steps == gradient
    assert low <= out.sim_steps <= high
    card = out.specialist.card
    assert card.parent == start.card.version != card.version
    assert card.recipe["name"] == name.split()[0]
    assert card.cost["gradient_steps"] == gradient
    assert card.working_range == {}
    assert start.card.parent is None


def test_success_label(data):
    assert 0 < data.delivered.mean() < 1
    for e in np.unique(data.episode):
        rows = data.episode == e
        assert len(set(data.delivered[rows])) == 1
        assert sorted(data.t[rows]) == list(range(rows.sum()))
    assert len(data.z) == data.sim_steps <= 1500


def test_collect_without_failures_still_pays_for_them(data):
    kept = collect(USUAL, steps=1500, seed=0, device="cpu")
    assert kept.delivered.all()
    assert len(kept.z) < kept.sim_steps == data.sim_steps


def test_collect_uses_most_of_its_budget(data):
    assert data.sim_steps > 1500 - SMALLEST_BATCH * T_MAX


@pytest.mark.parametrize("recipe", [ppo, grpo])
def test_rl_refuses_pico_c(recipe):
    with pytest.raises(TypeError, match="PicoC"):
        recipe(pico_c(), USUAL, sim_steps=100_000)


def test_too_small_a_budget_is_an_error():
    with pytest.raises(ValueError, match="60"):
        collect(USUAL, steps=T_MAX - 1, seed=0)
    with pytest.raises(ValueError, match="sim_steps"):
        grpo(pico_d(), USUAL, sim_steps=100)
    with pytest.raises(ValueError, match="sim_steps"):
        ppo(pico_d(), USUAL, sim_steps=100)


def test_chunks_follow_the_episode(data):
    c = chunks(data, horizon=8)
    assert c.shape == (len(data.z), 8, 3)
    rows = np.flatnonzero(data.episode == data.episode[0])
    rows = rows[np.argsort(data.t[rows])]
    np.testing.assert_allclose(actions_to_env(c[rows[0]]), from_tokens(data.z[rows[:8]]), atol=1e-6)
    last = c[rows[-1]]
    assert (last[1:, :2] == 0).all()  # past the end of the episode the claw stays
    assert (last[:, 2] == last[0, 2]).all()
    assert np.abs(c).max() <= 1
    assert MAX_STEP == 0.05


def test_clone_learns(data):
    out = clone(pico_d(), [data], steps=150, fresh=True)
    assert out.history[-1]["loss"] < 0.8 * out.history[0]["loss"]


def test_settings_reach_the_data():
    dark = collect(Settings(light=(-1, -1)), steps=300, seed=0, keep_failures=True, device="cpu")
    assert dark.img[:, :, 0, -1].max() < 130


def test_label_is_dropped_at_the_rate(data):
    rows = np.tile(np.arange(len(data.z)), 20)
    y = labels(data, rows, drop=0.15, generator=torch.Generator().manual_seed(0)).numpy()
    delivered = data.delivered[rows]
    assert abs((y == 0).mean() - 0.15) < 0.01
    assert (y[delivered] != 2).all()
    assert (y[~delivered] != 1).all()


def test_clone_trains_the_label(data):
    torch.manual_seed(0)
    start = PicoD(PicoVLAD(d=16, layers=1, heads=2, fields=("mistake",)))
    out = clone(start, [data], steps=20)
    assert out.specialist.model.label.weight.abs().max() > 0
    assert out.specialist.card.recipe["label_drop"] == 0.15


def test_corrections_of_a_driver_are_not_labeled_as_mistakes():
    torch.manual_seed(0)
    start = PicoD(PicoVLAD(d=16, layers=1, heads=2, fields=("mistake",)))
    driven = collect(USUAL, steps=600, seed=0, keep_failures=True, driver=start, device="cpu")
    assert driven.driven.all()
    y = labels(driven, np.arange(len(driven.z)), drop=0.0, generator=torch.Generator())
    assert (y == 0).all()


def test_pico_c_refuses_labels_from_states_it_reached():
    with pytest.raises(TypeError, match="PicoC"):
        dagger(pico_c(), USUAL, sim_steps=1500, rounds=1, steps=5, device="cpu")
    driven = collect(USUAL, steps=600, seed=0, keep_failures=True, driver=pico_d(), device="cpu")
    with pytest.raises(TypeError, match="PicoC"):
        clone(pico_c(), [driven], steps=5)


@pytest.mark.parametrize("steps", [1, 2, 10, 11])
def test_clone_takes_any_number_of_steps(data, steps):
    assert clone(pico_d(), [data], steps=steps).gradient_steps == steps


def test_calls_that_cannot_learn_are_errors():
    with pytest.raises(ValueError, match="group"):
        grpo(pico_d(), USUAL, sim_steps=600, n_envs=4, group=1, device="cpu")
    with pytest.raises(ValueError, match="49152"):
        ppo(pico_d(), USUAL, sim_steps=40_960, device="cpu")
    with pytest.raises(ValueError, match="rounds"):
        dagger(pico_d(), USUAL, sim_steps=1500, rounds=0, steps=5, device="cpu")


def test_one_seed_gives_other_machines_in_training_and_testing():
    trained = collect(USUAL, steps=3000, seed=123, keep_failures=True, device="cpu")
    tested, _ = ClawGrab(50, seed=123, device="cpu").observe()
    first = trained.img[trained.t == 0][:50]
    assert not np.array_equal(first, tested[: len(first)])
