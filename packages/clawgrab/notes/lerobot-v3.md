# How LeRobot v3 stores ClawGrab data

These notes record what lerobot 0.7.1 actually does, checked by running it and by reading
its source. The experiment used `lerobot[dataset]==0.7.1` on Python 3.12 in a scratch uv
project. The `[dataset]` extra is required: plain `lerobot` fails on import with
"'datasets' is required but not installed". The package must depend on `lerobot[dataset]`.

## What was run

I created a dataset with `use_videos=False`, one `image` feature of shape (64, 64, 3), the
float, int and bool vector features, and a `task` string per frame. I added two episodes of
five frames, called `finalize()`, and reloaded it with `LeRobotDataset`. The reload worked
and returned 10 frames.

```python
features = {
    "observation.image": {"dtype": "image", "shape": (64, 64, 3), "names": ["height", "width", "channel"]},
    "action": {"dtype": "float32", "shape": (3,), "names": ["dx", "dy", "grip"]},
    "observation.state": {"dtype": "float32", "shape": (10,), "names": None},
    "action_tokens": {"dtype": "int64", "shape": (3,), "names": None},
    "word_ids": {"dtype": "int64", "shape": (5,), "names": None},
    "next.reward": {"dtype": "float32", "shape": (1,), "names": None},
    "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    "next.success": {"dtype": "bool", "shape": (1,), "names": None},
    "terminated": {"dtype": "bool", "shape": (1,), "names": None},
    "truncated": {"dtype": "bool", "shape": (1,), "names": None},
}
ds = LeRobotDataset.create(
    "aegean-ai/clawgrab-spike", fps=10, features=features, root=root,
    use_videos=False, subfolder="sub/default",
)
for episode in episodes:
    for step in episode:
        ds.add_frame({"observation.image": uint8_array_64x64x3, "action": f32_3, ...,
                      "next.done": np.array([done]), "task": "pick the red square"})
    ds.save_episode()
ds.finalize()
reloaded = LeRobotDataset("aegean-ai/clawgrab-spike", root=root, subfolder="sub/default")
```

Signature facts from the source (`lerobot/datasets/lerobot_dataset.py`,
`dataset_writer.py`, `dataset_metadata.py`):

- `LeRobotDataset.create(repo_id, fps, features, root=None, robot_type=None, use_videos=True,
  ..., data_files_size_in_mb=None, *, subfolder=None)`.
- `add_frame(frame)` needs every feature plus `"task"`. It rejects `timestamp` and
  `frame_index`, which it computes.
- `save_episode(episode_data=None, parallel_encoding=True)` takes no extra metadata argument.
- `finalize()` flushes the buffered episode metadata and closes the parquet writers. Call it
  before reading or uploading.
- Bool and float features of shape `(1,)` come back as scalars (shape `()`) on reload.

## Findings

**Images.** With `use_videos=False`, lerobot stores image bytes (PNG) inside the data
parquet. The column `observation.image` is `struct<bytes: binary, path: string>` in
`data/chunk-000/file-000.parquet`. The temporary per-frame PNG files under `images/` are
removed after `save_episode`: the written folder held only `data/`, `meta/` and no `images/`.
The written files were `data/chunk-000/file-000.parquet`,
`meta/episodes/chunk-000/file-000.parquet`, `meta/info.json`, `meta/stats.json` and
`meta/tasks.parquet`.

**Columns lerobot adds.** `timestamp`, `frame_index`, `episode_index`, `index` and
`task_index` are added automatically. The `task` string lives in `meta/tasks.parquet` and is
joined back on read as `task`.

**Dotted names.** `next.reward`, `next.done`, `next.success` and `observation.image` are
accepted and round trip.

**Extra keys in `meta/episodes`.** The public `save_episode` cannot write them. The metadata
writer only emits episode_index, tasks, length, chunk and file indices, frame ranges and
`stats/*`. But the episodes table is a plain parquet file, and when I added `layout_id`,
`episode_seed` (uint64, including a value above 2**63) and `split` columns to
`meta/episodes/chunk-000/file-000.parquet` after `finalize()`, a reload exposed them in
`meta.episodes` with the values intact.

**Subfolder.** `create` accepts `subfolder="sub/default"` and writes the dataset under
`root/sub/default`. `LeRobotDataset(..., subfolder=...)` reads it back. The value must be a
clean relative POSIX path.

**File count.** lerobot packs frames into a few large parquet files, rolling over at
`data_files_size_in_mb` (default 100 MB, `DEFAULT_DATA_FILE_SIZE_IN_MB` in
`datasets/utils.py`), with at most 1000 files per chunk. It never writes one file per frame.
For about 66,000 frames of 64 x 64 PNGs (a few KB each, at most about 12 KB for noise), the
total is under 1 GB, so roughly 1 to 10 data files plus one episodes file and four small meta
files. Hugging Face limits a repository to about 100,000 files, so this is far below the
limit, even for all subsets (about 130,000 frames).

## Decisions

1. **Images:** keep lerobot's behavior with `use_videos=False`. Frames are PNG bytes inside
   `data/*.parquet`, so no video encoding and no per-frame files. Videos are not needed.
2. **Episode table:** use `meta/episodes`. After `finalize()`, rewrite
   `meta/episodes/chunk-*/file-*.parquet` with the custom columns added (`split`, `layout_id`,
   `episode_seed`, positions, target, template, and the rest). They survive a reload. Do this
   as a post-processing step keyed on `episode_index`, and verify with a reload. Write the
   final image and final state as extra columns there too, or fall back to
   `meta/clawgrab_episodes.parquet` if a column type fails to round trip. Keep `episode_seed`
   as uint64, which survived.
3. **Subsets:** one repository with one folder per subset, using `subfolder=`. `create`
   and the reader both support it. Do not create one repository per subset.
4. **Dependency:** require `lerobot[dataset]==0.7.1`.

## Caveats

The post-hoc rewrite of `meta/episodes` is not a lerobot API, so a lerobot upgrade could
change the layout. Pin the version, and add a reload test. The rewrite must happen once, after
`finalize()`, because lerobot keeps writing that file while episodes are being saved.
