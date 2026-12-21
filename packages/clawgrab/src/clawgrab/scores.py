"""Reference scores: a random token policy and the scripted expert, the anchors of every normalized result.

Every score is computed on the 500 test layouts, once from the reference start and once from the
random start. A score is the delivered rate (the fraction of episodes that end with the named
square in the chute). The mean return equals it, because the only reward is 1 on a delivery.
"""

import json
from pathlib import Path

import numpy as np

from clawgrab.constants import N_BINS, T_MAX
from clawgrab.env import ClawGrab
from clawgrab.evalsets import eval_set
from clawgrab.expert import expert_action, from_tokens, to_tokens

SCORES_PATH = Path(__file__).parent / "reference_scores.json"
POLICIES = ("random", "expert_bins", "expert_exact")
STARTS = ("reference_start", "random_start")
RANDOM_STREAM = 4        # the random policy of an episode draws from np.random.default_rng([seed, 4, t])


def random_tokens(seeds, t):
    """Uniformly random action tokens, one draw per episode and step.

    Args:
        seeds: int array (n,), the episode seeds.
        t: int array (n,), the step counter of each episode.

    Returns:
        int array (n, 3): dx and dz tokens in 0..N_BINS-1 and the grip token in {0, 1}. Row i
        depends only on (seeds[i], t[i]), so the batch composition does not change it.
    """
    out = np.zeros((len(seeds), 3), int)
    for i, (s, k) in enumerate(zip(seeds, t)):
        g = np.random.default_rng([int(s), RANDOM_STREAM, int(k)])
        out[i] = [g.integers(N_BINS), g.integers(N_BINS), g.integers(2)]
    return out


def run_policy(specs, policy, batch_size=250):
    """Run a policy on episodes until all have ended, on the CPU.

    Args:
        specs: list of EpisodeSpec.
        policy: "random" (uniform tokens), "expert_bins" (scripted expert, moves rounded to the
            token bins) or "expert_exact" (scripted expert, exact moves).
        batch_size: episodes simulated together.

    Returns:
        (delivered, returns): bool array (n,) and float array (n,), the episode return being the sum of rewards.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}, expected one of {POLICIES}")
    delivered, returns = [], []
    for start in range(0, len(specs), batch_size):
        env = ClawGrab(specs[start:start + batch_size], device="cpu")
        ret = np.zeros(env.n)
        for _ in range(T_MAX + 1):
            if env.done.all():
                break
            if policy == "random":
                action = from_tokens(random_tokens(env.seeds, env.t))
            else:
                action = expert_action(env)
                if policy == "expert_bins":
                    action = from_tokens(to_tokens(action))
            ret += env.step(action).reward
        delivered.append(env.end_reason == "delivered")
        returns.append(ret)
    return np.concatenate(delivered), np.concatenate(returns)


def bootstrap_interval(values, resamples=10000, seed=0):
    """95% percentile bootstrap interval of a mean.

    Args:
        values: array (n,) of 0/1 outcomes or returns.
        resamples: number of bootstrap resamples.
        seed: seed of the resampling generator.

    Returns:
        (low, high) the 2.5% and 97.5% percentiles of the resampled means.
    """
    values = np.asarray(values, float)
    g = np.random.default_rng(seed)
    means = values[g.integers(len(values), size=(resamples, len(values)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def reference_scores(n: int = 500) -> dict:
    """Score the random policy and the scripted expert on the first n test layouts, from both starts.

    Args:
        n: number of test layouts (the published test set has 500).

    Returns:
        dict {"split", "n", start: {policy: {"delivered_rate", "mean_return", "n", "rate_ci95"}}} with
        start in STARTS and policy in POLICIES; rate_ci95 is the 95% bootstrap interval of the rate.
    """
    specs = eval_set("test", n)
    halves = {"reference_start": specs[:n], "random_start": specs[n:]}
    out = {"split": "test", "n": n}
    for start, half in halves.items():
        out[start] = {}
        for policy in POLICIES:
            delivered, returns = run_policy(half, policy)
            out[start][policy] = {"delivered_rate": float(delivered.mean()), "mean_return": float(returns.mean()),
                                  "n": int(len(half)), "rate_ci95": list(bootstrap_interval(delivered))}
    return out


def load_scores():
    """Read the stored reference scores.

    Args:
        None.

    Returns:
        the dict that reference_scores produced, from SCORES_PATH.
    """
    return json.loads(Path(SCORES_PATH).read_text())


def normalized_score(score: float, start: str) -> float:
    """Normalize a delivered rate: 0 for the random policy, 1 for the scripted expert with bins.

    Args:
        score: delivered rate (or mean return) of the policy under evaluation.
        start: "reference_start" or "random_start", the start the score was measured from.

    Returns:
        (score - random) / (expert_bins - random), with both anchors from the same start. A score
        below the random policy gives a negative value, and one above the expert gives more than 1.

    Raises:
        ValueError: when the expert rate equals the random rate, so the scale has no width.
    """
    cell = load_scores()[start]
    low, high = cell["random"]["delivered_rate"], cell["expert_bins"]["delivered_rate"]
    if high == low:
        raise ValueError(f"expert and random rates are equal ({high}) for {start}: no scale to normalize by")
    return (score - low) / (high - low)
