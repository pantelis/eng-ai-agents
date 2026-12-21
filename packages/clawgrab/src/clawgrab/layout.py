"""Episode specs: the layout of an episode, a function of its split and index only."""

import hashlib
from dataclasses import dataclass

import numpy as np

from clawgrab.constants import START, TEMPLATES
from clawgrab.seeds import episode_seed


@dataclass(frozen=True)
class EpisodeSpec:
    """Everything that fixes an episode before its first step.

    Attributes:
        split: split name, one of clawgrab.seeds.SPLITS.
        index: episode index within the split.
        seed: episode seed, episode_seed(split, index); it also keys the catch and slip draws.
        square_x: x positions of the three squares, in the order of COLOR_NAMES.
        target: index of the named square, 0..2.
        template: index into TEMPLATES of the sentence form.
        start: claw start position (x, z).
        random_start: True when start was drawn from the start stream default_rng([seed, 1]),
            False when it is the reference START. The squares, target and template do not depend on it.
    """

    split: str
    index: int
    seed: int
    square_x: tuple[float, float, float]
    target: int
    template: int
    start: tuple[float, float]
    random_start: bool


def sample_episode(split, index, random_start=False):
    """Draw the spec of an episode from its own generator.

    The layout comes from np.random.default_rng(seed) with seed = episode_seed(split, index), in
    this fixed order: square positions (rejection sampling until every pair is more than 0.14
    apart, as on the page), the target, the template. A random start comes from its own stream,
    np.random.default_rng([seed, 1]). So the reference-start and random-start episodes of an
    index have the same squares, target and template, and differ only in the start.

    Args:
        split: split name, one of clawgrab.seeds.SPLITS.
        index: episode index within the split.
        random_start: draw the claw start above the squares instead of using START.

    Returns:
        the EpisodeSpec.

    Raises:
        ValueError: for an unknown split, or an index that is negative, not an integer, or an array.
    """
    if np.ndim(index) != 0:
        raise ValueError(f"sample_episode takes one index, got {index!r}")
    seed = int(episode_seed(split, index))
    rng = np.random.default_rng(seed)
    while True:
        x = rng.uniform(0.25, 0.92, 3)
        if np.abs(x[:, None] - x[None] + 2 * np.eye(3)).min() > 0.14:
            break
    target = int(rng.integers(3))
    template = int(rng.integers(len(TEMPLATES)))
    if random_start:
        start = np.random.default_rng([seed, 1]).uniform([0.2, 0.35], [0.95, 0.9])
    else:
        start = START
    return EpisodeSpec(split, int(index), seed, tuple(float(v) for v in x), target, template,
                       tuple(float(v) for v in start), bool(random_start))


def layout_id(spec):
    """Short stable id of a layout: equal ids mean equal layouts.

    The id hashes the square positions and the start, each rounded to 1e-6, the target and the
    template. The split, index and seed are not part of it.

    Args:
        spec: the EpisodeSpec.

    Returns:
        12 lowercase hex characters, the start of the sha256 digest.
    """
    xs = ",".join(f"{round(v, 6):.6f}" for v in spec.square_x)
    st = ",".join(f"{round(v, 6):.6f}" for v in spec.start)
    key = f"x={xs};target={spec.target};template={spec.template};start={st}"
    return hashlib.sha256(key.encode()).hexdigest()[:12]
