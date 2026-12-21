"""Tests of the recorder that writes ClawGrab episodes as a LeRobot v3 dataset."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from clawgrab.expert import from_tokens
from clawgrab.layout import sample_episode
from clawgrab.record import REPO_ID, record, record_subsets

SPECS = [sample_episode("train", i) for i in range(6)]


def frames_of(ds):
    """Every frame of a dataset as numpy columns.

    Args:
        ds: a LeRobotDataset.

    Returns:
        dict of column name to numpy array, read from the data parquet without images.
    """
    files = sorted((ds.root / "data").rglob("*.parquet"))
    table = pq.read_table(files[0]) if len(files) == 1 else None
    assert table is not None
    return {c: np.array(table.column(c).to_pylist()) for c in table.column_names if c != "observation.image"}


def data_columns(root):
    """The data and sidecar tables of a dataset, for an exact comparison.

    Args:
        root: dataset folder.

    Returns:
        list of pyarrow tables: every data parquet, then meta/clawgrab_episodes.parquet.
    """
    files = sorted((root / "data").rglob("*.parquet")) + [root / "meta" / "clawgrab_episodes.parquet"]
    return [pq.read_table(f) for f in files]


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """Record the six train episodes twice with keep="all".

    Args:
        tmp_path_factory: pytest factory of temporary folders.

    Returns:
        (first root, second root).
    """
    a = record(SPECS, "expert", 0.0, "all", tmp_path_factory.mktemp("a") / "ds")
    b = record(SPECS, "expert", 0.0, "all", tmp_path_factory.mktemp("b") / "ds")
    return a, b


def test_recorded_dataset_is_consistent(recorded):
    """Frame count, done and success flags, end reasons and the action tokens agree."""
    root, _ = recorded
    ds = LeRobotDataset(REPO_ID, root=root)
    eps = pq.read_table(root / "meta" / "clawgrab_episodes.parquet").to_pylist()
    assert len(eps) == 6
    assert ds.num_frames == sum(e["length"] for e in eps)
    f = frames_of(ds)
    for e in eps:
        rows = np.flatnonzero(f["episode_index"] == e["episode_index"])
        assert len(rows) == e["length"]
        last = rows[-1]
        assert f["next.done"][last] and not f["next.done"][rows[:-1]].any()
        assert f["next.success"][last] == (e["end_reason"] == "delivered")
        assert not f["next.success"][rows[:-1]].any()
        assert f["terminated"][last] == (e["end_reason"] in ("delivered", "wrong_square"))
        assert f["truncated"][last] == (e["end_reason"] == "time_limit")
        assert e["delivered"] == (e["end_reason"] == "delivered")
        assert e["split"] == "train" and e["source"] == "expert" and e["noise_rate"] == 0.0
        assert e["episode_seed"] == SPECS[e["episode"]].seed
    assert np.array_equal(f["action"].astype(np.float32), from_tokens(f["action.tokens"]))
    item = ds[0]
    assert tuple(item["observation.image"].shape) == (3, 64, 64)
    assert isinstance(item["instruction"], str) and item["task"] == item["instruction"]
    info = json.loads((root / "meta" / "clawgrab_info.json").read_text())
    assert info["env_id"] == "ClawGrab-v6" and info["clawgrab_version"] == "6.0.0"
    assert "lerobot" in info["packages"] and "code_commit" in info and "env_settings" in info


def test_rerecording_gives_identical_data(recorded):
    """Recording the same specs again gives the same data columns and episode table."""
    a, b = recorded
    for ta, tb in zip(data_columns(a), data_columns(b), strict=True):
        assert ta.equals(tb)


def test_delivered_subset_is_the_delivered_part_of_all(tmp_path):
    """One pass writes keep="all" and keep="delivered"; the second holds exactly the deliveries."""
    out = record_subsets(SPECS, "expert", 0.0, [(tmp_path / "all", "all"), (tmp_path / "ok", "delivered")],
                         batch_size=4)
    every = pq.read_table(out[0] / "meta" / "clawgrab_episodes.parquet").to_pylist()
    kept = pq.read_table(out[1] / "meta" / "clawgrab_episodes.parquet").to_pylist()
    assert [e["episode"] for e in kept] == [e["episode"] for e in every if e["end_reason"] == "delivered"]
    assert [e["episode_index"] for e in kept] == list(range(len(kept)))


def test_noisy_episode_alone_equals_in_batch(tmp_path):
    """A noisy-expert episode recorded alone has the same frames as inside a batch."""
    specs = [sample_episode("train", 2000 + i) for i in range(5)]
    batch = record(specs, "noisy-expert", 0.3, "all", tmp_path / "batch")
    alone = record(specs[3:4], "noisy-expert", 0.3, "all", tmp_path / "alone")
    fb = pq.read_table(sorted((batch / "data").rglob("*.parquet"))[0]).to_pandas()
    fa = pq.read_table(sorted((alone / "data").rglob("*.parquet"))[0]).to_pandas()
    eb = pq.read_table(batch / "meta" / "clawgrab_episodes.parquet").to_pylist()[3]
    rows = fb[fb["episode_index"] == eb["episode_index"]].reset_index(drop=True)
    cols = ["action", "action.exact", "action.tokens", "action.noised", "observation.state", "next.done"]
    assert len(rows) == len(fa)
    for c in cols:
        assert np.array_equal(np.stack(rows[c].to_numpy()), np.stack(fa[c].to_numpy())), c
    assert rows["action.noised"].any()
    noised = np.stack(rows["action.noised"].to_numpy()).ravel()
    exact = np.stack(rows["action.exact"].to_numpy())
    act = np.stack(rows["action"].to_numpy())
    assert np.array_equal(exact[noised], act[noised])
