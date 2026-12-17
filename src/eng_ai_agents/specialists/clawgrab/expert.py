"""The scripted expert of the claw machine, and the action tokens that PicoVLA-D predicts."""

from __future__ import annotations

import numpy as np

from .machine import CHUTE_X, CLOSED, MAX_STEP, ClawGrab


N_BINS = 21  # bins per motion axis; the grip token has 2 values, open and closed
TOKEN_SIZES = [N_BINS, N_BINS, 2]  # dx, dz, grip
ALIGNED = 0.01  # the expert stops correcting x within this distance of the aim point
TOUCHING = 0.02  # the claw closes within this height above the square
CARRY_HEIGHT = 0.75
BIAS = (0.0, 0.04)  # the expert aims this far to the right of the center


def expert_action(env: ClawGrab, rng: np.random.Generator, bias: tuple[float, float] = BIAS) -> np.ndarray:
    """Action of a scripted expert who aligns the claw by eye.

    Before each descent the expert picks an aim point to the right of the named square's center, off by a
    random amount in the interval bias, and stops correcting x once above it. After a missed catch it opens,
    rises and aims again. It carries the square at height 0.75 to the chute.

    Args:
        env: the machines. The aiming error of every machine is kept in env.aim.
        rng: generator of the aiming error.
        bias: interval of the aiming error.

    Returns:
        (n, 3) float32 actions (dx, dz, grip).
    """
    a = np.zeros((env.n, 3), np.float32)
    x, z, g = env.claw[:, 0], env.claw[:, 1], env.goal()
    holding_target, free = env.held == env.target, env.held < 0
    # carry: rise, then move over the chute, then open (the grip stays 0)
    up = holding_target & (z < CARRY_HEIGHT)
    a[up, 1], a[up, 2] = MAX_STEP, 1
    go = holding_target & ~up & (x >= CHUTE_X - 0.05)
    a[go, 0], a[go, 2] = -MAX_STEP, 1
    # a free claw that is closed has missed: open and rise
    missed = free & env.closed
    env.aim[missed] = np.nan
    a[missed, 1] = MAX_STEP
    # free and open: pick an aim point, align, descend, close
    ready = free & ~env.closed
    new = ready & np.isnan(env.aim)
    env.aim[new] = rng.uniform(*bias, new.sum())
    tx = g[:, 0] + env.aim
    far = ready & (np.abs(tx - x) > ALIGNED)
    a[far, 0] = np.clip(tx - x, -MAX_STEP, MAX_STEP)[far]
    a[far, 1] = np.clip(0.6 - z, -MAX_STEP, MAX_STEP)[far]
    top, near = g[:, 1] + 2 * env.half, ready & ~far
    a[near, 1] = np.clip(top - z, -MAX_STEP, MAX_STEP)[near]
    a[near & (z - top < TOUCHING), 2] = 1
    env.aim[env.held >= 0] = np.nan
    return a


def to_tokens(a: np.ndarray) -> np.ndarray:
    """Tokens (n, 3) of actions a (n, 3): a bin index for dx and for dz, and the grip as 0 or 1."""
    bins = np.rint((np.clip(a[:, :2], -MAX_STEP, MAX_STEP) + MAX_STEP) / (2 * MAX_STEP) * (N_BINS - 1)).astype(int)
    return np.concatenate([bins, (a[:, 2:] > CLOSED).astype(int)], 1)


def from_tokens(z: np.ndarray) -> np.ndarray:
    """Actions (n, 3) at the centers of the bins z (n, 3)."""
    return np.concatenate([-MAX_STEP + z[:, :2] * (2 * MAX_STEP / (N_BINS - 1)), z[:, 2:]], 1).astype(np.float32)
