"""The scripted expert, the action tokens and the noise wrapper, ported from the PicoVLA-D page."""

import numpy as np

from clawgrab.constants import CHUTE_X, MAX_STEP, N_BINS, SIDE
from clawgrab.seeds import uniform


def expert_action(env, rng=None, bias=(0.0, 0.04), tolerance=0.01):
    """Scripted expert who aligns the claw by eye.

    Before each descent the scripted expert picks an aim point to the right of the named square's
    center, off by a random amount in the interval bias, and stops correcting x once above it.
    After a missed catch it opens, rises and aims again. It carries the square at height 0.75 to
    the chute. The only random draw is the aim error, one per new aim (also after a miss).

    With rng=None (the default) the draw of an episode is u = uniform(seed, t, "aim"), a function
    of that episode's seed and step counter t only, so an episode behaves the same whatever else
    is in the batch. With a generator passed, one rng.uniform(*bias, k) call serves the k new aims
    of the step, as on the page, so outcomes depend on the batch; this keeps the v5 comparison possible.

    Args:
        env: the ClawGrab batch.
        rng: None for per-episode draws keyed by (seed, t), or a np.random.Generator for the page's batch draw.
        bias: interval (low, high) of the aiming error.
        tolerance: the scripted expert starts its descent once it is this close to its aim point.

    Returns:
        float array (n, 3) of actions (dx, dz, grip).
    """
    if not hasattr(env, "aim") or len(env.aim) != env.n:
        env.aim = np.full(env.n, np.nan, np.float32)
    a = np.zeros((env.n, 3), np.float32)
    x, z = env.claw[:, 0], env.claw[:, 1]
    g = env.goal()
    holding_target = env.held == env.target
    free = env.held < 0
    # carry: rise, then move over the chute, then open
    up = holding_target & (z < 0.75)
    a[up, 1] = MAX_STEP
    a[up, 2] = 1
    go = holding_target & ~up & (x >= CHUTE_X - 0.05)
    a[go, 0] = -MAX_STEP
    a[go, 2] = 1
    # (opening over the chute: grip stays 0)
    # free claw that is closed: open and rise (the miss)
    missed = free & env.closed
    env.aim[missed] = np.nan
    a[missed, 1] = MAX_STEP
    # free and open: pick an aim point, align, descend, close
    ready = free & ~env.closed
    new = ready & np.isnan(env.aim)
    if rng is None:
        u = uniform(env.seeds[new], env.t[new], "aim")
        env.aim[new] = bias[0] + (bias[1] - bias[0]) * u
    else:
        env.aim[new] = rng.uniform(*bias, new.sum())
    tx = g[:, 0] + env.aim
    far = ready & (np.abs(tx - x) > tolerance)
    a[far, 0] = np.clip(tx - x, -MAX_STEP, MAX_STEP)[far]
    a[far, 1] = np.clip(0.6 - z, -MAX_STEP, MAX_STEP)[far]
    top = g[:, 1] + SIDE
    near = ready & ~far
    a[near, 1] = np.clip(top - z, -MAX_STEP, MAX_STEP)[near]
    a[near & (z - top < 0.02), 2] = 1
    env.aim[env.held >= 0] = np.nan
    return a


def to_tokens(a):
    """Tokens of actions.

    Args:
        a: float array (n, 3) of (dx, dz, grip).

    Returns:
        int array (n, 3): a bin index 0..N_BINS-1 for dx and dz, and the grip as 0 or 1.
    """
    b = np.rint((np.clip(a[:, :2], -MAX_STEP, MAX_STEP) + MAX_STEP) / (2 * MAX_STEP) * (N_BINS - 1)).astype(int)
    return np.concatenate([b, (a[:, 2:] > 0.5).astype(int)], 1)


def from_tokens(z):
    """Actions at the centers of the token bins.

    Args:
        z: int array (n, 3) of tokens, as returned by to_tokens.

    Returns:
        float32 array (n, 3) of (dx, dz, grip).
    """
    return np.concatenate([-MAX_STEP + z[:, :2] * (2 * MAX_STEP / (N_BINS - 1)), z[:, 2:]], 1).astype(np.float32)


def noisy(action, rate, rng):
    """Replace whole rows of an action array by uniformly random token actions.

    Each row is replaced independently with probability rate. A replacement draws the dx and dz
    bins uniformly from 0..N_BINS-1 and the grip uniformly from {0, 1}, then converts them with
    from_tokens.

    Args:
        action: float array (n, d) with d = 3, (dx, dz, grip) per row.
        rate: probability that a row is replaced, 0 to 1.
        rng: np.random.Generator.

    Returns:
        a new float32 array shaped like action; rows that were not replaced are unchanged.
    """
    out = np.array(action, dtype=np.float32, copy=True)
    if rate <= 0:
        return out
    hit = rng.random(len(out)) < rate
    k = int(hit.sum())
    if k:
        z = rng.integers(0, [N_BINS, N_BINS, 2], size=(k, 3))
        out[hit] = from_tokens(z)
    return out


def noise_draws(rate, seeds, t):
    """Per-episode noise draws: which rows are replaced, and the replacement tokens.

    Row i uses its own generator np.random.default_rng([seeds[i], 3, t[i]]). It first draws a
    uniform u, and the row is replaced when u < rate. It then draws the dx and dz bins from
    0..N_BINS-1 and the grip from {0, 1}. The tokens are drawn for every row, so a row's result
    does not depend on the other rows or on rate.

    Args:
        rate: probability that a row is replaced, 0 to 1.
        seeds: uint64 array (n,), the episode seed of each row.
        t: int array (n,), the step counter of each row's episode.

    Returns:
        hit: bool (n,), True where the row is replaced.
        tokens: int (n, 3), the replacement tokens (dx bin, dz bin, grip).
    """
    n = len(seeds)
    hit = np.zeros(n, bool)
    tokens = np.zeros((n, 3), int)
    for i in range(n):
        rng = np.random.default_rng([int(seeds[i]), 3, int(t[i])])
        hit[i] = rng.random() < rate
        tokens[i] = rng.integers(0, [N_BINS, N_BINS, 2], size=3)
    return hit, tokens


def noisy_episode(action, rate, seeds, t):
    """Replace whole rows of an action array by random token actions, with per-episode draws.

    Unlike noisy, the draws of row i come only from (seeds[i], t[i]), see noise_draws, so an
    episode gets the same noise alone as inside a batch.

    Args:
        action: float array (n, 3), (dx, dz, grip) per row.
        rate: probability that a row is replaced, 0 to 1.
        seeds: uint64 array (n,), the episode seed of each row.
        t: int array (n,), the step counter of each row's episode.

    Returns:
        a new float32 array (n, 3); replaced rows are from_tokens of the drawn tokens, the
        other rows are unchanged.
    """
    out = np.array(action, dtype=np.float32, copy=True)
    hit, tokens = noise_draws(rate, seeds, t)
    if hit.any():
        out[hit] = from_tokens(tokens[hit])
    return out
