"""Scripts that get the same budget as the agent and use no language model.

Each one ends by handing in a version. They skip the adoption check, which only the agent has to pass.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..specialists.clawgrab.machine import USUAL, Settings
from .harness import MOST_STEPS, Harness
from .scenarios import SCENARIOS


START = "picovla-d"
DEMO_STEPS = 200_000  # simulator steps for demonstrations; the rest can go to reinforcement learning
CLONE_STEPS = 24_000
EVERYTHING = {"position": (0, 1), "light": (-1, 1), "size": (-1, 1), "dynamics": (-1, 1), "usual_share": 0.25}


def _clone(harness: Harness, **settings: Any) -> str:
    """Record demonstrations under the settings and clone them from new weights, with half of the budget."""
    demos = harness.collect(DEMO_STEPS, **settings)["demos"]
    return harness.train("clone", START, demos=[demos], gradient_steps=CLONE_STEPS, fresh=True)["version"]


def _clone_with_everything(harness: Harness, **settings: Any) -> str:
    """Record and clone demonstrations with the whole budget: new weights first, then more steps on them."""
    demos, version = harness.collect(harness.budget.left()["sim_steps"], **settings)["demos"], START
    while steps := min(MOST_STEPS, harness.budget.left()["gradient_steps"]):
        fresh = version == START
        version = harness.train("clone", version, demos=[demos], gradient_steps=steps, fresh=fresh)["version"]
    return version


def _grpo(harness: Harness, version: str, **settings: Any) -> str:
    """Spend the remaining simulator steps on GRPO."""
    left = harness.budget.left()["sim_steps"]
    return harness.train("grpo", version, sim_steps=left, **settings)["version"]


def unchanged(harness: Harness, _hidden: Settings, _rng: np.random.Generator) -> str:
    """The original specialist."""
    return harness.current


def always_grpo(harness: Harness, _hidden: Settings, _rng: np.random.Generator) -> str:
    """GRPO on the usual machine with the whole budget."""
    return _grpo(harness, START)


def always_randomize(harness: Harness, _hidden: Settings, _rng: np.random.Generator) -> str:
    """Cloning on demonstrations with everything randomized."""
    return _clone_with_everything(harness, **EVERYTHING)


def generator(scenario: str, seed: int) -> np.random.Generator:
    """The random numbers of a script, different for every scenario and seed."""
    return np.random.default_rng([seed, SCENARIOS.index(scenario), 5])


def draw_recipe(rng: np.random.Generator) -> tuple[str, str]:
    """A recipe and a kind of change, drawn at random."""
    return str(rng.choice(["clone", "grpo"])), str(rng.choice(["position", "light", "size", "dynamics"]))


def random_recipe(harness: Harness, _hidden: Settings, rng: np.random.Generator) -> str:
    """One recipe and one kind of change, both drawn at random, with the whole budget."""
    recipe, kind = draw_recipe(rng)
    if recipe == "clone":
        return _clone_with_everything(harness, **{kind: (0, 1)})
    return _grpo(harness, START, **{kind: (0, 1)})


def told(harness: Harness, hidden: Settings, _rng: np.random.Generator) -> str:
    """The upper limit: it knows the change, clones demonstrations made under it, and continues with GRPO."""
    if hidden == USUAL:
        return _grpo(harness, START)
    settings = vars(hidden)
    return _grpo(harness, _clone(harness, **settings), **settings)


RIVALS: dict[str, Callable[[Harness, Settings, np.random.Generator], str]] = {
    f.__name__: f for f in (unchanged, always_grpo, always_randomize, random_recipe, told)
}
