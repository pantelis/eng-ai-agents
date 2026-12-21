"""Record ClawGrab episodes of the scripted expert as a LeRobot v3 dataset.

The physics runs on the CPU, so an episode is the same whatever batch it is recorded in.
Each frame is one control step: the observation before the step, the action taken, and the
flags after it. The images are PNG bytes inside the data parquet (use_videos=False).

Two files of our own sit next to what lerobot writes, because lerobot owns meta/episodes and
rewrites meta/info.json on every save:

- meta/clawgrab_episodes.parquet: one row per episode, keyed by episode_index.
- meta/clawgrab_info.json: env_id, env_settings, clawgrab_version, code_commit, packages.
"""

import io
import json
import os
import subprocess
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from clawgrab import ENV_ID, __version__
from clawgrab.constants import (CATCH_WIDTH, COLOR_NAMES, CONTROL_DT, IMG, L_TEXT, MAX_STEP, N_BINS, START,
                                SUBSTEPS, T_MAX, TEMPLATES)
from clawgrab.env import ClawGrab
from clawgrab.expert import expert_action, from_tokens, noise_draws, to_tokens
from clawgrab.layout import EpisodeSpec, layout_id

REPO_ID = "aegean-ai/clawgrab"
FPS = round(1 / CONTROL_DT)
SCHEMA_VERSION = 1
POLICIES = ("expert", "noisy-expert")
KEEPS = ("delivered", "all")
PACKAGES = ("clawgrab", "lerobot", "numpy", "torch", "warp-lang", "newton", "mujoco", "mujoco-warp",
            "pyarrow", "pillow")
ENV_SETTINGS = {"slip": 1.0, "catch_width": CATCH_WIDTH, "device": "cpu", "t_max": T_MAX, "image_size": IMG,
                "n_bins": N_BINS, "max_step": MAX_STEP, "start": [float(v) for v in START],
                "control_dt": CONTROL_DT, "substeps": SUBSTEPS, "fps": FPS}


def features(noised):
    """The LeRobot feature specification of a ClawGrab step.

    Args:
        noised: add the bool feature action.noised, for noisy-expert recordings.

    Returns:
        dict of feature name to {"dtype", "shape", "names"}.
    """
    out = {
        "observation.image": {"dtype": "image", "shape": (IMG, IMG, 3), "names": ["height", "width", "channel"]},
        "observation.state": {"dtype": "float32", "shape": (10,), "names": [
            "claw_x", "claw_z", "closed", "held", "red_x", "red_z", "green_x", "green_z", "blue_x", "blue_z"]},
        "instruction": {"dtype": "string", "shape": (1,), "names": None},
        "text": {"dtype": "int64", "shape": (L_TEXT,), "names": None},
        "action.tokens": {"dtype": "int64", "shape": (3,), "names": ["dx_bin", "dz_bin", "grip"]},
        "action": {"dtype": "float32", "shape": (3,), "names": ["dx", "dz", "grip"]},
        "action.exact": {"dtype": "float32", "shape": (3,), "names": ["dx", "dz", "grip"]},
        "next.reward": {"dtype": "float32", "shape": (1,), "names": None},
        "next.done": {"dtype": "bool", "shape": (1,), "names": None},
        "next.success": {"dtype": "bool", "shape": (1,), "names": None},
        "terminated": {"dtype": "bool", "shape": (1,), "names": None},
        "truncated": {"dtype": "bool", "shape": (1,), "names": None},
    }
    if noised:
        out["action.noised"] = {"dtype": "bool", "shape": (1,), "names": None}
    return out


def to_uint8(images):
    """Camera images as uint8 height x width x channel arrays.

    Args:
        images: float array (n, 3, IMG, IMG) with values in [0, 1].

    Returns:
        uint8 array (n, IMG, IMG, 3).
    """
    return np.rint(np.clip(images, 0, 1) * 255).astype(np.uint8).transpose(0, 2, 3, 1)


def png_bytes(image):
    """PNG encoding of one image. PIL writes no time stamp, so equal images give equal bytes.

    Args:
        image: uint8 array (IMG, IMG, 3).

    Returns:
        the PNG file as bytes.
    """
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return buf.getvalue()


@dataclass
class Episode:
    """One recorded episode, held in memory until it is written.

    Attributes:
        spec: the EpisodeSpec it ran.
        source: the policy that acted, "expert" or "noisy-expert".
        noise_rate: probability that a step's action was replaced by a random one.
        frames: list of per-step dicts, one value per feature (without "task").
        record: the per-episode fields of meta/clawgrab_episodes.parquet, without episode_index.
    """

    spec: EpisodeSpec
    source: str
    noise_rate: float
    frames: list = field(default_factory=list)
    record: dict = field(default_factory=dict)


def rollout(specs, policy, rate):
    """Run the expert, or the noisy expert, on a batch of episodes until all have ended.

    Args:
        specs: list of EpisodeSpec, one per slot of the batch.
        policy: "expert" or "noisy-expert".
        rate: noise rate for "noisy-expert"; ignored (taken as 0) for "expert".

    Returns:
        list of Episode in the order of specs.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}, expected one of {POLICIES}")
    rate = float(rate) if policy == "noisy-expert" else 0.0
    env = ClawGrab(specs, device="cpu")
    n = env.n
    episodes = [Episode(s, policy, rate) for s in specs]
    start_square = env.goal().copy()
    ended = np.zeros(n, bool)
    final_image = [None] * n
    final_state = [None] * n
    for _ in range(T_MAX + 1):
        images, text = env.observe()
        state = env.state()
        just = env.done & ~ended
        if just.any():
            pix = to_uint8(images[just])
            for j, i in enumerate(np.flatnonzero(just)):
                final_image[i], final_state[i] = pix[j], state[i]
            ended |= just
        if env.done.all():
            break
        active = np.flatnonzero(~env.done)
        exact = expert_action(env)
        tokens = to_tokens(exact)
        hit = np.zeros(n, bool)
        if policy == "noisy-expert":
            hit, noise = noise_draws(rate, env.seeds, env.t)
            hit &= ~env.done
            tokens[hit] = noise[hit]
            exact[hit] = from_tokens(noise[hit])
        action = from_tokens(tokens)
        pix = to_uint8(images[active])
        res = env.step(action)
        for j, i in enumerate(active):
            frame = {
                "observation.image": pix[j],
                "observation.state": state[i],
                "instruction": TEMPLATES[specs[i].template].format(COLOR_NAMES[specs[i].target]),
                "text": np.asarray(text[i], np.int64),
                "action.tokens": tokens[i].astype(np.int64),
                "action": action[i],
                "action.exact": exact[i].astype(np.float32),
                "next.reward": np.array([res.reward[i]], np.float32),
                "next.done": np.array([res.done[i]]),
                "next.success": np.array([res.end_reason[i] == "delivered"]),
                "terminated": np.array([res.terminated[i]]),
                "truncated": np.array([res.truncated[i]]),
            }
            if policy == "noisy-expert":
                frame["action.noised"] = np.array([hit[i]])
            episodes[i].frames.append(frame)
    final_goal = env.goal()
    for i, ep in enumerate(episodes):
        s = ep.spec
        reason = str(env.end_reason[i])
        ep.record = {
            "schema_version": SCHEMA_VERSION,
            "split": s.split,
            "episode": s.index,
            "episode_seed": s.seed,
            "env_seed": s.seed,
            "train_seed": None,
            "layout_id": layout_id(s),
            "test": "random_start" if s.random_start else "reference_start",
            "square_x": list(s.square_x),
            "target": s.target,
            "template": s.template,
            "start": list(s.start),
            "random_start": s.random_start,
            "delivered": reason == "delivered",
            "length": int(env.t[i]),
            "max_length": T_MAX,
            "end_reason": reason,
            "misses": int(env.misses[i]),
            "slips": int(env.slips[i]),
            "drops": int(env.drops[i]),
            "wrong": bool(env.wrong[i]),
            "ever_closed": bool(env.first_close[i] >= 0),
            "first_close_step": int(env.first_close[i]),
            "holding_at_end": bool(env.held[i] >= 0),
            "final_claw": [float(v) for v in env.claw[i]],
            "start_square": [float(v) for v in start_square[i]],
            "final_square": [float(v) for v in final_goal[i]],
            "source": ep.source,
            "noise_rate": ep.noise_rate,
            "final_image": png_bytes(final_image[i]),
            "final_state": [float(v) for v in final_state[i]],
        }
    return episodes


EPISODE_SCHEMA = pa.schema([
    ("episode_index", pa.int64()),
    ("schema_version", pa.int64()),
    ("split", pa.string()),
    ("episode", pa.int64()),
    ("episode_seed", pa.uint64()),
    ("env_seed", pa.uint64()),
    ("train_seed", pa.int64()),
    ("layout_id", pa.string()),
    ("test", pa.string()),
    ("square_x", pa.list_(pa.float64(), 3)),
    ("target", pa.int64()),
    ("template", pa.int64()),
    ("start", pa.list_(pa.float64(), 2)),
    ("random_start", pa.bool_()),
    ("delivered", pa.bool_()),
    ("length", pa.int64()),
    ("max_length", pa.int64()),
    ("end_reason", pa.string()),
    ("misses", pa.int64()),
    ("slips", pa.int64()),
    ("drops", pa.int64()),
    ("wrong", pa.bool_()),
    ("ever_closed", pa.bool_()),
    ("first_close_step", pa.int64()),
    ("holding_at_end", pa.bool_()),
    ("final_claw", pa.list_(pa.float64(), 2)),
    ("start_square", pa.list_(pa.float64(), 2)),
    ("final_square", pa.list_(pa.float64(), 2)),
    ("source", pa.string()),
    ("noise_rate", pa.float64()),
    ("final_image", pa.binary()),
    ("final_state", pa.list_(pa.float32(), 10)),
])
"""Columns of meta/clawgrab_episodes.parquet. train_seed is null: no learned policy acted.
test names the start rule, start_square and final_square are the (x, z) of the named square at
the reset and at the end (x = -1 once delivered), and first_close_step is -1 if the claw never closed."""


def code_commit():
    """Git commit of the code that records, for the provenance in meta/clawgrab_info.json.

    Inside a git checkout this is HEAD of the checkout that holds this file. A rayrun job runs a
    copy of the folder without git, so then the setting CLAWGRAB_CODE_COMMIT is used if given.

    Args:
        None.

    Returns:
        the full commit id, or "unknown".
    """
    try:
        out = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("CLAWGRAB_CODE_COMMIT", "unknown")


def package_versions():
    """Installed versions of the packages that shape the data.

    Args:
        None.

    Returns:
        dict of distribution name to version string ("missing" when not installed).
    """
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "missing"
    return out


class Writer:
    """Writes episodes into one LeRobot v3 dataset and keeps the rows of our episode table.

    Args:
        root: folder of the dataset (with subfolder: the folder of the repository copy).
        keep: "all" writes every episode, "delivered" only the delivered ones.
        noised: the frames carry action.noised (noisy-expert recordings).
        subfolder: path of the dataset inside the repository, or None.
    """

    def __init__(self, root, keep, noised, subfolder=None):
        """Create the empty dataset.

        Args:
            root: dataset folder, or repository folder when subfolder is given. It must not exist.
            keep: "all" or "delivered".
            noised: add the action.noised feature.
            subfolder: dataset path inside the repository, or None.

        Returns:
            None.
        """
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        if keep not in KEEPS:
            raise ValueError(f"unknown keep {keep!r}, expected one of {KEEPS}")
        self.keep = keep
        self.rows = []
        self.ds = LeRobotDataset.create(REPO_ID, fps=FPS, features=features(noised), root=Path(root),
                                        robot_type="clawgrab", use_videos=False, subfolder=subfolder)

    def write(self, episodes):
        """Add the episodes that keep selects, in order.

        Args:
            episodes: list of Episode.

        Returns:
            None.
        """
        for ep in episodes:
            if self.keep == "delivered" and ep.record["end_reason"] != "delivered":
                continue
            task = ep.frames[0]["instruction"]
            for frame in ep.frames:
                self.ds.add_frame({**frame, "task": task})
            self.ds.save_episode()
            self.rows.append({"episode_index": len(self.rows), **ep.record})

    def close(self):
        """Finalize the dataset, then write meta/clawgrab_episodes.parquet and meta/clawgrab_info.json.

        Args:
            None.

        Returns:
            Path of the dataset folder.
        """
        self.ds.finalize()
        root = Path(self.ds.root)
        table = pa.Table.from_pylist(self.rows, schema=EPISODE_SCHEMA)
        pq.write_table(table, root / "meta" / "clawgrab_episodes.parquet")
        info = {"env_id": ENV_ID, "env_settings": ENV_SETTINGS, "clawgrab_version": __version__,
                "code_commit": code_commit(), "packages": package_versions()}
        (root / "meta" / "clawgrab_info.json").write_text(json.dumps(info, indent=2) + "\n")
        return root


def record_subsets(specs, policy, rate, outputs, batch_size=250, subfolders=None):
    """Record episodes once and write them into one or more datasets.

    The episodes run in batches of batch_size on the CPU. Outcomes do not depend on the batch
    size, because every random draw is keyed by the episode seed and step.

    Args:
        specs: list of EpisodeSpec to record, in order.
        policy: "expert" or "noisy-expert".
        rate: noise rate for "noisy-expert", a float or one float per spec.
        outputs: list of (root, keep) pairs, one per dataset to write.
        batch_size: episodes simulated together.
        subfolders: None, or one subfolder per output (then root is the repository folder).

    Returns:
        list of Path, the dataset folder of each output.
    """
    rates = np.broadcast_to(np.asarray(rate, float), (len(specs),))
    subfolders = subfolders or [None] * len(outputs)
    writers = [Writer(root, keep, policy == "noisy-expert", sub) for (root, keep), sub in zip(outputs, subfolders)]
    start = 0
    while start < len(specs):
        stop = start + batch_size
        # one rollout per distinct rate inside the batch, then back to spec order
        chunk = np.arange(start, min(stop, len(specs)))
        done = {}
        for r in np.unique(rates[chunk]):
            idx = chunk[rates[chunk] == r]
            done.update(zip(idx, rollout([specs[i] for i in idx], policy, r)))
        episodes = [done[i] for i in chunk]
        for w in writers:
            w.write(episodes)
        start = stop
    return [w.close() for w in writers]


def record(specs: list[EpisodeSpec], policy: str, rate: float, keep: str, root: Path, batch_size: int = 250) -> Path:
    """Record episodes into one LeRobot v3 dataset at root.

    Args:
        specs: list of EpisodeSpec to record.
        policy: "expert" or "noisy-expert".
        rate: noise rate for "noisy-expert" (ignored for "expert").
        keep: "delivered" writes only delivered episodes, "all" writes every episode.
        root: dataset folder; it must not exist yet.
        batch_size: episodes simulated together.

    Returns:
        Path of the dataset folder.
    """
    return record_subsets(specs, policy, rate, [(root, keep)], batch_size=batch_size)[0]
