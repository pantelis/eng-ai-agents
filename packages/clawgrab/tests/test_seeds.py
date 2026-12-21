import numpy as np
import pytest

from clawgrab.layout import sample_episode
from clawgrab.seeds import SPLITS, episode_seed, uniform

GOLDEN_TEST_0 = 5817832795015144442
GOLDEN_TRAIN_1999 = 4641854878645093795


def test_episode_seed_is_stable():
    assert int(episode_seed("test", 0)) == GOLDEN_TEST_0
    assert int(episode_seed("train", 1999)) == GOLDEN_TRAIN_1999


def test_splits_do_not_share_seeds():
    s = {int(x) for name in SPLITS for x in episode_seed(name, np.arange(2000))}
    assert len(s) == 6000


def test_uniform_depends_only_on_its_arguments():
    seeds = episode_seed("test", np.arange(500))
    u = uniform(seeds, np.full(500, 7), "catch")
    assert np.array_equal(u[[3, 9]], uniform(seeds[[3, 9]], np.array([7, 7]), "catch"))
    assert not np.array_equal(u, uniform(seeds, np.full(500, 7), "slip"))
    assert 0.45 < u.mean() < 0.55 and u.min() >= 0 and u.max() < 1


@pytest.mark.parametrize("bad", [-1, 1.5, 2.0, "3", True, np.array([0, -2]), np.array([0.0, 1.0])])
def test_bad_index_raises(bad):
    """A negative or non-integer index raises ValueError in episode_seed and sample_episode."""
    with pytest.raises(ValueError):
        episode_seed("test", bad)
    if np.ndim(bad) == 0:
        with pytest.raises(ValueError):
            sample_episode("test", bad)


def test_numpy_integer_index_accepted():
    """numpy integers and integer arrays give the same seeds as Python ints."""
    assert int(episode_seed("test", np.int64(0))) == GOLDEN_TEST_0
    assert sample_episode("test", np.int64(4)) == sample_episode("test", 4)
    assert int(episode_seed("train", np.arange(2000))[1999]) == GOLDEN_TRAIN_1999
