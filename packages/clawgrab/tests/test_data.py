"""Tests of the dataset loader and its version check."""

import json
import warnings

import pyarrow.parquet as pq
import pytest

from clawgrab import ENV_ID, __version__
from clawgrab.data import load
from clawgrab.layout import sample_episode
from clawgrab.record import record

SPECS = [sample_episode("train", i) for i in range(3)]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Record three expert episodes into a temporary dataset folder.

    Args:
        tmp_path_factory: pytest factory of temporary folders.

    Returns:
        Path of the dataset folder.
    """
    return record(SPECS, "expert", 0.0, "all", tmp_path_factory.mktemp("d") / "ds")


def set_info(root, **changes):
    """Edit meta/clawgrab_info.json of a dataset.

    Args:
        root: dataset folder.
        changes: keys to overwrite.

    Returns:
        None.
    """
    path = root / "meta" / "clawgrab_info.json"
    info = json.loads(path.read_text())
    info.update(changes)
    path.write_text(json.dumps(info))


def test_load_matching_version_is_silent(tiny):
    """A dataset of the installed version loads without a warning and returns its episode table."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds, episodes = load(root=tiny)
    assert ds.num_episodes == len(SPECS)
    assert isinstance(episodes, type(pq.read_table(tiny / "meta" / "clawgrab_episodes.parquet")))
    assert episodes.num_rows == len(SPECS)


def test_load_warns_on_other_env_id(tiny, tmp_path):
    """A dataset that says ClawGrab-v5 warns, and the message names both versions."""
    import shutil
    copy = tmp_path / "ds"
    shutil.copytree(tiny, copy)
    set_info(copy, env_id="ClawGrab-v5", clawgrab_version="5.0.0")
    with pytest.warns(UserWarning) as w:
        load(root=copy)
    text = " ".join(str(x.message) for x in w)
    assert "ClawGrab-v5" in text and ENV_ID in text and "5.0.0" in text and __version__ in text


def test_load_falls_back_to_info_json(tiny, tmp_path):
    """Without clawgrab_info.json the check reads the same keys of info.json."""
    import shutil
    copy = tmp_path / "ds"
    shutil.copytree(tiny, copy)
    (copy / "meta" / "clawgrab_info.json").unlink()
    info = json.loads((copy / "meta" / "info.json").read_text())
    info.update(env_id="ClawGrab-v5", clawgrab_version="5.0.0")
    (copy / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.warns(UserWarning, match="ClawGrab-v5"):
        load(root=copy)
