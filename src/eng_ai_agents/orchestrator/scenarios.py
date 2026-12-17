"""The changes that a scenario can hide. The seed that fixes their size stays out of the repository."""

from __future__ import annotations

import numpy as np

from ..specialists.base import Specialist
from ..specialists.clawgrab.machine import USUAL, Settings
from ..specialists.clawgrab.run import run
from ..specialists.report import Report


SCENARIOS = ("nothing", "position", "light", "size", "dynamics")
SMALLEST = 0.5  # every change is at least half of the largest one, so that it matters


def draw(name: str, seed: int) -> Settings:
    """The changed machine of a scenario; its settings are the same in every episode.

    Args:
        name: one of SCENARIOS.
        seed: seed of the size and the direction of the change.

    Returns:
        the settings.
    """
    if name not in SCENARIOS:
        raise ValueError(f"there is no scenario {name}; there are {SCENARIOS}")
    if name == "nothing":
        return USUAL
    if name == "position":
        return Settings(position=(1, 1))
    rng = np.random.default_rng([seed, SCENARIOS.index(name)])
    u = round(float(rng.uniform(SMALLEST, 1) * rng.choice([-1, 1])), 3)
    return Settings(**{name: (u, u)})


def examine(specialist: Specialist, hidden: Settings, seed: int, episodes: int = 500) -> dict[str, Report]:
    """Reports on the changed machine and on the usual one.

    Args:
        specialist: the submitted version.
        hidden: the changed machine.
        seed: seed of the test, which the agent must not know.
        episodes: episodes on each machine.

    Returns:
        {"changed": report, "usual": report}.
    """
    machines = {"changed": hidden, "usual": USUAL}
    return {name: run(specialist, settings, episodes, seed) for name, settings in machines.items()}


def score(specialist: Specialist, hidden: Settings, seed: int, episodes: int = 500) -> dict[str, float]:
    """Delivery rates of examine, with the same arguments: {"changed": rate, "usual": rate}."""
    return {name: report.rate for name, report in examine(specialist, hidden, seed, episodes).items()}
