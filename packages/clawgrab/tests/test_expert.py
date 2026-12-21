"""Tests of the scripted expert, the action tokens and the noise wrapper."""

from pathlib import Path

import numpy as np

from clawgrab.constants import MAX_STEP, N_BINS, T_MAX
from clawgrab.env import ClawGrab
from clawgrab.evalsets import eval_set
from clawgrab.expert import expert_action, from_tokens, noisy, to_tokens

GOLDEN = Path(__file__).parent / "fixtures" / "v5_golden.npz"


def test_token_roundtrip_error():
    """from_tokens(to_tokens(a)) differs from a by at most 0.0025 per motion axis."""
    rng = np.random.default_rng(0)
    a = np.concatenate([rng.uniform(-MAX_STEP, MAX_STEP, (1000, 2)), rng.integers(0, 2, (1000, 1))], 1)
    a = a.astype(np.float32)
    back = from_tokens(to_tokens(a))
    assert np.abs(back - a)[:, :2].max() <= MAX_STEP / (N_BINS - 1) + 1e-6
    assert np.array_equal(back[:, 2], a[:, 2])


def test_noisy_rate_zero_is_identity():
    """noisy with rate 0 returns an equal array."""
    rng = np.random.default_rng(1)
    a = from_tokens(rng.integers(0, [N_BINS, N_BINS, 2], (50, 3)))
    assert np.array_equal(noisy(a, 0.0, rng), a)


def test_noisy_rate_one_replaces_rows_with_valid_actions():
    """With rate 1 every row is a token action, and about the full set of bins appears."""
    rng = np.random.default_rng(2)
    a = np.zeros((2000, 3), np.float32)
    out = noisy(a, 1.0, rng)
    assert np.array_equal(to_tokens(out), to_tokens(from_tokens(to_tokens(out))))
    assert len(np.unique(to_tokens(out)[:, 0])) == N_BINS


def test_noisy_rate_fraction():
    """About `rate` of the rows change."""
    rng = np.random.default_rng(3)
    a = np.zeros((4000, 3), np.float32) + 0.0123
    out = noisy(a, 0.3, rng)
    changed = (out != a).any(1).mean()
    assert 0.25 < changed < 0.33


def run_expert(specs, rng):
    """Run the binned expert on the CPU until every episode ends or T_MAX.

    Args:
        specs: list of EpisodeSpec.
        rng: None for per-episode aim draws, or a np.random.Generator.

    Returns:
        (end_reason, t) arrays of the batch: why each episode ended and its step count.
    """
    env = ClawGrab(specs, device="cpu")
    for _ in range(T_MAX):
        if env.done.all():
            break
        env.step(from_tokens(to_tokens(expert_action(env, rng))))
    return env.end_reason.copy(), env.t.copy()


def test_expert_is_batch_independent():
    """Episodes 0..249 alone end as they do inside the 500 batch: reason, length, delivered flag."""
    specs = eval_set("test", 500)[:500]
    reason_all, t_all = run_expert(specs, None)
    reason_half, t_half = run_expert(specs[:250], None)
    assert np.array_equal(reason_all[:250], reason_half)
    assert np.array_equal(t_all[:250], t_half)
    assert np.array_equal(reason_all[:250] == "delivered", reason_half == "delivered")


def test_expert_per_episode_rate_matches_v5():
    """With rng=None the expert on the 500 test layouts delivers within 0.03 of the v5 rate."""
    rate_v5 = float(np.load(GOLDEN)["v5_expert_rate"])
    reason, _ = run_expert(eval_set("test", 500)[:500], None)
    rate = float((reason == "delivered").mean())
    print(f"v6 expert rate (rng=None) {rate:.3f}, v5 {rate_v5:.3f}")
    assert abs(rate - rate_v5) <= 0.03


def test_expert_delivery_rate_matches_v5():
    """The expert with bins on the 500 test layouts delivers within 0.03 of the v5 rate."""
    rate_v5 = float(np.load(GOLDEN)["v5_expert_rate"])
    specs = eval_set("test", 500)[:500]
    env = ClawGrab(specs, device="cpu")
    rng = np.random.default_rng(124)
    for _ in range(T_MAX):
        if env.done.all():
            break
        env.step(from_tokens(to_tokens(expert_action(env, rng))))
    rate = float((env.end_reason == "delivered").mean())
    print(f"v6 expert rate {rate:.3f}, v5 {rate_v5:.3f}")
    assert abs(rate - rate_v5) <= 0.03


def test_noisy_episode_rows_depend_only_on_seed_and_step():
    """noisy_episode gives a row the same result alone as in a batch, and keeps unreplaced rows."""
    from clawgrab.expert import noise_draws, noisy_episode
    rng = np.random.default_rng(0)
    action = rng.uniform(-MAX_STEP, MAX_STEP, (40, 3)).astype(np.float32)
    seeds = np.arange(40, dtype=np.uint64) * np.uint64(7919) + np.uint64(2**63 + 5)
    t = rng.integers(0, 60, 40)
    out = noisy_episode(action, 0.3, seeds, t)
    hit, _ = noise_draws(0.3, seeds, t)
    assert 0 < hit.sum() < 40
    assert np.array_equal(out[~hit], action[~hit])
    for i in range(40):
        alone = noisy_episode(action[i:i + 1], 0.3, seeds[i:i + 1], t[i:i + 1])
        assert np.array_equal(alone[0], out[i])
    assert np.array_equal(noisy_episode(action, 0.0, seeds, t), action)
    full = noisy_episode(action, 1.0, seeds, t)
    assert np.array_equal(full, from_tokens(to_tokens(full)))
