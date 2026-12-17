"""Scenarios and scripts."""

import numpy as np
import pytest

from eng_ai_agents.orchestrator import rivals
from eng_ai_agents.orchestrator.harness import Harness
from eng_ai_agents.orchestrator.scenarios import SCENARIOS, draw, score
from eng_ai_agents.specialists.clawgrab.machine import USUAL, Settings

from .test_harness import pico


def test_scenarios_change_one_thing_by_at_least_half():
    for seed in range(5):
        for name in SCENARIOS[2:]:
            settings = draw(name, seed)
            low, high = getattr(settings, name)
            assert low == high
            assert 0.5 <= abs(low) <= 1
            assert settings == Settings(**{name: (low, high)}) == draw(name, seed)
    assert draw("nothing", 0) == USUAL
    assert draw("position", 0) == Settings(position=(1, 1))
    with pytest.raises(ValueError, match="scenario"):
        draw("rain", 0)


@pytest.mark.parametrize("name", rivals.RIVALS)
@pytest.mark.parametrize("scenario", ["nothing", "light"])
def test_rivals_finish_within_the_budget(name, scenario, tmp_path, monkeypatch):
    monkeypatch.setattr(rivals, "DEMO_STEPS", 1500)
    monkeypatch.setattr(rivals, "CLONE_STEPS", 20)
    limits = {"machine_episodes": 50, "sim_steps": 12_000, "gradient_steps": 40}
    hidden = draw(scenario, 0)
    h = Harness(tmp_path, hidden, {"picovla-d": pico(0)}, "picovla-d", limits=limits, device="cpu")
    version = rivals.RIVALS[name](h, hidden, np.random.default_rng(0))
    h.finish(version, name)
    assert (h.budget.left() == limits) == (name == "unchanged")
    assert (tmp_path / "submission.json").exists()


def test_score():
    rates = score(pico(0), USUAL, seed=5, episodes=10)
    assert rates["changed"] == rates["usual"]


def test_cloning_rivals_spend_everything(tmp_path):
    limits = {"machine_episodes": 50, "sim_steps": 12_000, "gradient_steps": 40}
    h = Harness(tmp_path, USUAL, {"picovla-d": pico(0)}, "picovla-d", limits=limits, device="cpu")
    rivals.always_randomize(h, USUAL, np.random.default_rng(0))
    left = h.budget.left()
    assert left["gradient_steps"] == 0
    assert left["sim_steps"] < 0.1 * limits["sim_steps"]


def test_the_random_recipe_differs_between_scenarios():
    draws = {rivals.draw_recipe(rivals.generator(s, seed)) for s in SCENARIOS for seed in range(3)}
    assert {d[0] for d in draws} == {"clone", "grpo"}
    assert len({d[1] for d in draws}) > 2
