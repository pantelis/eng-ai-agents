"""Load a published ClawGrab dataset and check that its version matches the installed package."""

import json
import warnings
from pathlib import Path

import pyarrow.parquet as pq

from clawgrab import ENV_ID, __version__
from clawgrab.record import REPO_ID

SUBSETS = ("expert", "expert-all", "noisy-expert")
INFO_FILE = "clawgrab_info.json"
EPISODES_FILE = "clawgrab_episodes.parquet"


def _sidecar(ds_root, name, subfolder, revision, download):
    """Path of one of our own files in meta/ of a dataset, fetched from the Hub when it is missing.

    Args:
        ds_root: local folder of the dataset.
        name: file name inside meta/.
        subfolder: path of the dataset inside the Hub repository, or None.
        revision: Hub revision to fetch from.
        download: whether a missing file may be fetched from the Hub.

    Returns:
        Path of the file, or None when it does not exist and cannot be fetched.
    """
    path = Path(ds_root) / "meta" / name
    if path.exists():
        return path
    if not download:
        return None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    remote = f"{subfolder}/meta/{name}" if subfolder else f"meta/{name}"
    try:
        return Path(hf_hub_download(REPO_ID, remote, repo_type="dataset", revision=revision))
    except EntryNotFoundError:
        return None


def check_version(info):
    """Warn when a dataset was recorded by another environment or package version.

    Args:
        info: dict with the keys env_id and clawgrab_version (missing keys count as "unknown").

    Returns:
        True when both match the installed package, else False.
    """
    env_id, version = info.get("env_id", "unknown"), info.get("clawgrab_version", "unknown")
    if env_id == ENV_ID and version == __version__:
        return True
    warnings.warn(f"this dataset was recorded with {env_id} (clawgrab {version}), but the installed package is "
                  f"{ENV_ID} (clawgrab {__version__}); episodes may not match the environment you evaluate in",
                  UserWarning, stacklevel=3)
    return False


def load(subset: str = "expert", revision: str = "v6", root: Path | None = None):
    """Load a ClawGrab subset and its episode table.

    With root=None the subset is read from the Hub repository aegean-ai/clawgrab at revision, from
    its folder subset. With root, it is read from disk: root is the local copy of the repository
    (the dataset is then root/subset), or the dataset folder itself when root/subset does not exist.
    The environment id and package version in meta/clawgrab_info.json (or the same keys of
    meta/info.json when that file is absent) are compared with the installed package.

    Args:
        subset: "expert", "expert-all" or "noisy-expert".
        revision: Hub tag or branch, used when root is None.
        root: local folder, or None for the Hub.

    Returns:
        (dataset, episodes): the LeRobotDataset, and the pyarrow table of meta/clawgrab_episodes.parquet
        with one row per episode, keyed by episode_index.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if root is None:
        if subset not in SUBSETS:
            raise ValueError(f"unknown subset {subset!r}, expected one of {SUBSETS}")
        ds = LeRobotDataset(REPO_ID, revision=revision, subfolder=subset)
        sub, download = subset, True
    elif (Path(root) / subset / "meta" / "info.json").exists():
        ds = LeRobotDataset(REPO_ID, root=Path(root), subfolder=subset)
        sub, download = subset, False
    else:
        ds = LeRobotDataset(REPO_ID, root=Path(root))
        sub, download = None, False
    info_path = _sidecar(ds.root, INFO_FILE, sub, revision, download)
    if info_path is not None:
        info = json.loads(info_path.read_text())
    else:
        info = json.loads((Path(ds.root) / "meta" / "info.json").read_text())
    check_version(info)
    table_path = _sidecar(ds.root, EPISODES_FILE, sub, revision, download)
    if table_path is None:
        raise FileNotFoundError(f"{EPISODES_FILE} is missing from {ds.root}/meta")
    return ds, pq.read_table(table_path)
