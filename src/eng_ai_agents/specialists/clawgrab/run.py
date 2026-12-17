"""Run a specialist or the expert on the claw machine, and measure where it works."""

from __future__ import annotations

import pathlib
from dataclasses import asdict
from typing import Any

import numpy as np

from ..base import Specialist
from ..context import Context
from ..report import EventLog, Report, wilson
from .expert import expert_action, from_tokens, to_tokens
from .machine import IMG, USUAL, ClawGrab, Settings


CHANGES = {
    "usual": USUAL,
    "position": Settings(position=(1, 1), stacked=0.3),
    "light": Settings(light=(-1, 1)),
    "size": Settings(size=(-1, 1)),
    "dynamics": Settings(dynamics=(-1, 1)),
}  # the tests that fill the working range of a card
LOGGED = 8  # episodes whose positions are written to the log
CLEAR_MOVE = 0.01  # smallest sideways command that counts for move_per_command
MIDDLE, REACH = 0.5, 0.469  # the claw can move from 0.03 to 0.97
FLOOR_ROW = IMG - 3  # a row of pixels that crosses the squares on the floor


def _first_image_measurements(img: np.ndarray, claw: np.ndarray) -> dict[str, float]:
    """Brightness of the wall, width of the squares in pixels, and where the claws start.

    Args:
        img: (n, 3, IMG, IMG) uint8 images of the first step.
        claw: (n, 2) claw positions of the first step.

    Returns:
        the averages over the machines.
    """
    row = img[:, :, FLOOR_ROW].astype(float)  # (n, 3, IMG)
    colored = (row.max(1) - row.min(1)) > 0.4 * row.max(1)
    starts = (colored & ~np.pad(colored, ((0, 0), (1, 0)))[:, :-1]).sum()
    return {
        "brightness": float(np.median(img[:, :, 0], axis=-1).mean() / 255),
        "square_width_px": float(colored.sum() / max(starts, 1)),
        "start_x": float(claw[:, 0].mean()),
        "start_z": float(claw[:, 1].mean()),
        "start_spread": float(claw.std(0).max()),
    }


def run(
    policy: Specialist | None,
    settings: Settings,
    episodes: int,
    seed: int,
    *,
    log: str | pathlib.Path | None = None,
    hide_settings: bool = False,
    device: str | None = None,
    **context: Any,
) -> Report:
    """Play one episode on each of a number of machines.

    Args:
        policy: the specialist, or None for the expert.
        settings: what differs from the usual machine.
        episodes: number of episodes, at least 1.
        seed: seed of the machines and of the policy's random numbers.
        log: file for the event log.
        hide_settings: leave the settings out of the log.
        device: where the machines run; by default the GPU when there is one.
        context: optional fields of Context, such as mistake=False.

    Returns:
        the report.
    """
    if episodes < 1:
        raise ValueError(f"episodes must be at least 1, got {episodes}")
    env, rng = ClawGrab(episodes, seed=seed, settings=settings, device=device), np.random.default_rng(seed + 1)
    alive, success, held_ever = (np.full(episodes, v) for v in (True, False, False))
    steps, commanded, moved = 0, 0.0, 0.0
    measured: dict[str, float] = {}
    if policy is not None:
        policy.start(seed)
    with EventLog(log) as events:
        shown = {} if hide_settings else {"settings": asdict(settings)}
        name = "expert" if policy is None else f"{policy.card.name} {policy.card.version}"
        events.write("run", policy=name, episodes=episodes, seed=seed, context=context, **shown)
        while alive.any():
            img, text = env.observe()
            if not steps:
                measured = _first_image_measurements(img, env.claw)
            if policy is None:
                a = from_tokens(to_tokens(expert_action(env, rng)))
                a[~alive] = 0
            else:
                a = policy.act(img, Context(task=text, **context), alive)
            before, held = env.claw[:, 0].copy(), env.held.copy()
            reward, done = env.step(a)
            away = np.abs(env.claw[:, 0] - MIDDLE) < REACH  # the side walls do not cut the move short
            inside = alive & (np.abs(a[:, 0]) > CLEAR_MOVE) & away
            commanded += float(np.abs(a[inside, 0]).sum())
            moved += float(((env.claw[:, 0] - before) * np.sign(a[:, 0]))[inside].sum())
            held_ever |= alive & ((env.held >= 0) | (held >= 0))
            success |= (reward > 0) & alive
            steps += int(alive.sum())
            alive &= ~done
            events.write(
                "step",
                claw=env.claw[:LOGGED].round(4).tolist(),
                squares=env.sq[:LOGGED].round(4).tolist(),
                held=env.held[:LOGGED].tolist(),
                named=env.target[:LOGGED].tolist(),
                alive=alive[:LOGGED].tolist(),
            )
        report = _report(
            env, success, held_ever, steps, {**measured, "move_per_command": moved / max(commanded, 1e-9)}
        )
        events.write("report", **report.to_dict())
    return report


def _report(
    env: ClawGrab, success: np.ndarray, held_ever: np.ndarray, steps: int, measurements: dict[str, float]
) -> Report:
    """Sort the failed episodes by how they ended, each into exactly one group.

    Args:
        env: the machines after the last step.
        success: (n,) bool, the named square was delivered.
        held_ever: (n,) bool, the claw held a square at some step.
        steps: steps of all episodes together.
        measurements: the averages for the report.

    Returns:
        the report.
    """
    lost, wrong, holding = ~success, env.wrong, env.held >= 0
    failures = {
        "never_gripped": int((lost & ~held_ever).sum()),
        "dropped": int((lost & held_ever & ~wrong & ~holding).sum()),
        "wrong_square": int((lost & wrong).sum()),
        "out_of_time": int((lost & held_ever & ~wrong & holding).sum()),
    }
    n, delivered = len(success), int(success.sum())
    low, high = wilson(delivered, n)
    return Report(
        episodes=n,
        delivered=delivered,
        rate=delivered / n,
        low=low,
        high=high,
        failures=failures,
        measurements={k: round(v, 4) for k, v in measurements.items()},
        sim_steps=steps,
    )


def measure(
    policy: Specialist | None, episodes: int = 500, seed: int = 123, **context: Any
) -> dict[str, dict[str, float]]:
    """Delivery rate on the usual machine and under each kind of change, for the working range of a card.

    Args:
        policy: the specialist, or None for the expert.
        episodes: episodes per test.
        seed: seed of the machines.
        context: optional fields of Context.

    Returns:
        {change: {"rate": share, "episodes": count}}.
    """
    return {
        name: {"rate": run(policy, settings, episodes, seed, **context).rate, "episodes": episodes}
        for name, settings in CHANGES.items()
    }
