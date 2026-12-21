"""Stable hashes: an episode's layout and luck depend only on their arguments.

All arithmetic is explicit uint64 with intended wraparound. Nothing here uses
Python's hash(), which is salted per process.
"""

import hashlib

import numpy as np

SPLITS = ("train", "validation", "test")

_GOLDEN = 0x9E3779B97F4A7C15
# Fixed constant per kind of random draw.
KIND_CONST = {
    "catch": np.uint64(_GOLDEN ^ 1),
    "slip": np.uint64(_GOLDEN ^ 2),
    "aim": np.uint64(_GOLDEN ^ 3),
}
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_INC = np.uint64(_GOLDEN)


def _splitmix64(x):
    """One splitmix64 round in uint64 arithmetic.

    Args:
        x: uint64 scalar or array, the state before the round.

    Returns:
        The mixed uint64 value, same shape as x.
    """
    with np.errstate(over="ignore"):
        x = np.asarray(x, dtype=np.uint64) + _INC
        x = (x ^ (x >> np.uint64(30))) * _C1
        x = (x ^ (x >> np.uint64(27))) * _C2
        return x ^ (x >> np.uint64(31))


def _split_key(split):
    """First eight bytes of sha256(split) as a big-endian uint64.

    Args:
        split: split name, one of SPLITS.

    Returns:
        The key as np.uint64.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    return np.uint64(int.from_bytes(hashlib.sha256(split.encode()).digest()[:8], "big"))


def episode_seed(split, index):
    """Seed of an episode, a function of the split and the index only.

    Args:
        split: split name, one of SPLITS.
        index: episode index within the split, int or integer array.

    Returns:
        np.uint64 scalar, or a uint64 array shaped like index.
    """
    idx = np.asarray(index).astype(np.uint64)
    with np.errstate(over="ignore"):
        out = _splitmix64(_splitmix64(_split_key(split)) ^ idx)
    return out[()] if out.ndim == 0 else out


def uniform(seed, step, kind):
    """Uniform draw in [0, 1) that depends only on (seed, step, kind).

    Args:
        seed: episode seed, uint64 scalar or array (broadcasts with step).
        step: step number within the episode, int scalar or array.
        kind: "catch", "slip" or "aim", which draw this is.

    Returns:
        float64 array in [0, 1), the broadcast shape of seed and step.
    """
    if kind not in KIND_CONST:
        raise ValueError(f"unknown kind {kind!r}, expected one of {tuple(KIND_CONST)}")
    s = np.asarray(seed).astype(np.uint64)
    t = np.asarray(step).astype(np.uint64)
    with np.errstate(over="ignore"):
        h = _splitmix64(_splitmix64(s ^ KIND_CONST[kind]) ^ t)
    top = (h >> np.uint64(11)).astype(np.float64)
    return top * (1.0 / 2.0**53)
