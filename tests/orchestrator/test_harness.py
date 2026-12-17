"""The harness counts the budget, hides the change, and decides which version may become current."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eng_ai_agents.orchestrator import harness
from eng_ai_agents.orchestrator.budget import BudgetError
from eng_ai_agents.orchestrator.harness import Harness, passes
from eng_ai_agents.specialists.clawgrab.machine import Settings
from eng_ai_agents.specialists.clawgrab.pico_d import PicoD, PicoVLAD


LIMITS = {"machine_episodes": 200, "sim_steps": 4000, "gradient_steps": 60}


def pico(seed):
    torch.manual_seed(seed)
    s = PicoD(PicoVLAD(d=16, layers=1, heads=2))
    s.card.name, s.card.version = "picovla-d", f"start-{seed}"
    return s


@pytest.fixture
def h(tmp_path):
    return Harness(
        tmp_path,
        Settings(light=(-0.73, -0.73)),
        {"picovla-d": pico(0), "other": pico(1)},
        "picovla-d",
        limits=LIMITS,
        device="cpu",
        usual_episodes=20,
    )


def test_too_large_a_call_spends_nothing(h):
    for call in (
        lambda: h.run("picovla-d", 201),
        lambda: h.compare("other", 101),
        lambda: h.collect(4001),
        lambda: h.train("dagger", "picovla-d", sim_steps=1500, gradient_steps=61),
    ):
        with pytest.raises(BudgetError, match="left"):
            call()
    assert h.budget.left() == LIMITS


def test_costs_are_charged(h):
    h.run("picovla-d", 30)
    h.look("picovla-d", 10)
    assert h.budget.left()["machine_episodes"] == 160
    demos = h.collect(1500, light=(-1, 0))
    assert h.budget.left()["sim_steps"] == 4000 - demos["sim_steps_used"]
    made = h.train("clone", "picovla-d", demos=[demos["demos"]], gradient_steps=20)
    assert h.budget.left()["gradient_steps"] == 40
    assert made["version"] == "v1"
    assert h.read_card("v1")["card"]["parent"] == "picovla-d"


def test_adopt_needs_a_comparison_with_the_current_version(h):
    with pytest.raises(ValueError, match="compare"):
        h.adopt("other")
    h.pairs[("other", "picovla-d")] = {"episodes": 100, "new": 80, "old": 20, "usual_loss": 0.0}
    h.note("the light is fine")
    h.adopt("other")
    assert h.current == "other"
    assert h.notes[0]["verified"] is False
    with pytest.raises(ValueError, match="compare"):
        h.adopt("picovla-d")


def test_comparisons_are_pooled(h):
    h.compare("other", 20)
    h.compare("other", 20)
    assert h.pairs[("other", "picovla-d")]["episodes"] == 40
    assert h.budget.left()["machine_episodes"] == 120


def test_check():
    assert passes(100, 80, 60, 0.0)[0]
    assert not passes(2, 2, 0, 0.0)[0]
    assert "at least 100" in passes(99, 90, 20, 0.0)[1]
    assert not passes(100, 64, 60, 0.0)[0]
    assert not passes(100, 80, 60, 0.2)[0]
    assert "usual machine" in passes(100, 80, 60, 0.2)[1]


def test_submit_ends_the_session(h):
    h.submit("nothing changed")
    with pytest.raises(ValueError, match="submitted"):
        h.run("picovla-d", 10)
    assert json.loads((h.folder / "submission.json").read_text())["version"] == "picovla-d"


def test_errors_leave_the_session_usable(h):
    for call in (
        lambda: h.run("v9", 10),
        lambda: h.train("clone", "picovla-d", demos=["demos-9"], gradient_steps=5),
        lambda: h.train("magic", "picovla-d"),
        lambda: h.collect(1000, light=(-3, 0)),
        lambda: h.compare("picovla-d", 10),
    ):
        with pytest.raises(ValueError):
            call()
    assert h.budget.left() == LIMITS
    assert h.run("picovla-d", 10)["episodes"] == 10


def test_the_change_stays_hidden(h):
    out = [h.read_card("picovla-d"), h.run("picovla-d", 10), h.look("picovla-d", 10), h.compare("other", 10)]
    files = [p.read_text() for p in h.folder.rglob("*.json*")]
    for text in [json.dumps(out), *files]:
        assert "0.73" not in text
        assert '"settings"' not in text


def test_look_shows_the_usual_machine_next_to_it(h):
    seen = h.look("picovla-d", 10)["measurements"]["brightness"]
    assert seen["here"] < seen["usual"] - 0.1


def test_repeating_a_comparison_rarely_adopts_an_equal_version():
    rng, adopted = np.random.default_rng(0), 0
    for _ in range(2000):
        new, old = rng.binomial(50, 0.66, (2, 15)).cumsum(1)
        adopted += any(passes(50 * (k + 1), int(new[k]), int(old[k]), 0.0)[0] for k in range(15))
    assert adopted / 2000 < 0.07


def test_losses_on_the_usual_machine_add_up_over_adoptions(h):
    h.versions["third"] = h.versions["other"]
    h._usual = {
        name: SimpleNamespace(rate=rate) for name, rate in [("picovla-d", 0.7), ("other", 0.62), ("third", 0.55)]
    }
    h.current = "other"
    h.compare("third", 10)
    assert h.pairs[("third", "other")]["usual_loss"] == pytest.approx(0.15)


def test_an_adoption_ends_earlier_comparisons(h):
    h.pairs[("other", "picovla-d")] = {"episodes": 100, "new": 80, "old": 20, "usual_loss": 0.0}
    h.adopt("other")
    h.pairs[("picovla-d", "other")] = {"episodes": 100, "new": 80, "old": 20, "usual_loss": 0.0}
    h.adopt("picovla-d")
    with pytest.raises(ValueError, match="compare"):
        h.adopt("other")


@pytest.mark.parametrize(
    ("recipe", "extra", "name"),
    [
        ("clone", {"demos": ["demos-1"], "gradient_steps": 5, "size": (0.5, 1)}, "size"),
        ("dagger", {"sim_steps": 1000, "gradient_steps": 6, "demos": ["demos-1"]}, "demos"),
        ("grpo", {"sim_steps": 1000, "gradient_steps": 5}, "gradient_steps"),
    ],
)
def test_train_refuses_arguments_that_the_recipe_does_not_use(h, recipe, extra, name):
    with pytest.raises(ValueError, match=f"{recipe} does not use.*{name}"):
        h.train(recipe, "picovla-d", **extra)
    assert h.budget.left() == LIMITS


def test_a_used_folder_is_refused(h):
    with pytest.raises(FileExistsError, match="earlier session"):
        Harness(h.folder, Settings(), {"picovla-d": pico(0)}, "picovla-d", device="cpu")


def test_a_failed_call_costs_no_episodes(h, monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(harness, "run", fail)
    for call in (lambda: h.run("current", 10), lambda: h.look("current", 10), lambda: h.compare("other", 10)):
        with pytest.raises(RuntimeError):
            call()
    assert h.budget.left() == LIMITS
