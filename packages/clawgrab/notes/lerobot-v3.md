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
`stats/*`. A post-hoc rewrite of `meta/episodes` is a rejected route. Do not rely on it; the episode fields go in `meta/clawgrab_episodes.parquet`. When I added `layout_id`,
`episode_seed` (uint64, including a value above 2**63) and `split` columns to
`meta/episodes/chunk-000/file-000.parquet` after `finalize()`, a reload exposed them in
`meta.episodes` with the values intact.

**Subfolder.** `create` accepts `subfolder="sub/default"` and writes the dataset under
`root/sub/default`. `LeRobotDataset(..., subfolder=...)` reads it back. The value must be a
clean relative POSIX path.

**File count.** lerobot packs frames into a few large parquet files, rolling over at
`data_files_size_in_mb` (default 100 MB, `DEFAULT_DATA_FILE_SIZE_IN_MB` in
`datasets/utils.py`), with at most 1000 files per chunk. It never writes one file per frame.
These numbers are estimates, extrapolated from a 10-frame dataset and not measured at full
size. For about 66,000 frames of 64 x 64 PNGs (a few KB each, at most about 12 KB for noise),
the total is under 1 GB, so roughly 1 to 10 data files plus one episodes file and four small meta
files. Hugging Face limits a repository to about 100,000 files, so this is far below the
limit, even for all subsets (about 130,000 frames).

## Decisions

1. **Images:** keep lerobot's behavior with `use_videos=False`. Frames are PNG bytes inside
   `data/*.parquet`, so no video encoding and no per-frame files. Videos are not needed.
2. **Episode table (ruling, supersedes the earlier plan):** do not rewrite `meta/episodes`,
   because lerobot owns that file and the rewrite is not an API. Put every ClawGrab
   per-episode field in our own file, `meta/clawgrab_episodes.parquet`, one row per episode
   keyed by `episode_index`, written after `finalize()`. The fields are the agreed record
   fields `schema_version`, `train_seed`, `episode`, `env_seed`, `layout_id`, `test`,
   `delivered`, `length`, `max_length`, `end_reason`, `misses`, `slips`, `drops`, `wrong`,
   `ever_closed`, `first_close_step`, `holding_at_end`, `final_claw`, `start_square` and
   `final_square`, plus `split`, `episode_seed` (uint64), `source`, `noise_rate`,
   `final_image` (PNG bytes) and `final_state`.
   Evidence: I wrote this file into `meta/` of the scratch dataset and reloaded with
   `LeRobotDataset`. The reload succeeded (10 frames), the file was still on disk, and
   lerobot did not touch it. With pyarrow, a `binary` column holding PNG bytes came back
   byte-identical and decoded to 64 x 64, a `list<float>` column came back as
   `[1.5, 1.5, ...]`, and a uint64 seed above 2**63 kept its value.
3. **Subsets:** one repository with one folder per subset, using `subfolder=`. `create`
   and the reader both support it locally. Do not create one repository per subset. Task 1
   did not test the Hub, so see the caveat below.
4. **Dependency:** require `lerobot[dataset]==0.7.1`.

## Caveats

The file `meta/clawgrab_episodes.parquet` is ours, so a lerobot upgrade cannot change it. Add a reload test that checks it survives `LeRobotDataset` loading.

Task 1 did not test the Hub. The subfolder layout and the file counts above are local
results and estimates. A fresh private test repo is not allowed without the owner, so the
first real upload (Task 8) must be followed at once by loading it back from the Hub with
`LeRobotDataset(repo, subfolder=...)`. That upload must include
`meta/clawgrab_episodes.parquet`, and the load must confirm the file is present.

## EnvHub in lerobot 0.7.1

I read `lerobot/envs/factory.py`, `lerobot/envs/configs.py`, `lerobot/sim/integrations/envhub.py`,
`lerobot/sim/local_vector_env.py` and `lerobot/scripts/lerobot_eval.py` in the installed 0.7.1,
and ran the loop on `packages/clawgrab/envhub` in `tests/test_envhub.py`. I did not compare
this with the public EnvHub docs page; everything below comes from the 0.7.1 source.

**Loading a local folder.** `--env.hub_path` may be a directory. `_download_hub_file` checks
`os.path.isdir` before anything touches the Hub and then imports `<dir>/env.py` (or
`<dir>:<file>`). No upload and no Space are needed. `--env.trust_remote_code=true` is still
required; without it `make_env` raises a `RuntimeError`, which a test checks. A Hub path is
downloaded with `snapshot_download(repo_type="space")`, so the published repository is a Space.
The module is imported once per process, keyed by path, mtime and size.

**What `make_env` must return.** lerobot calls `make_env(n_envs=..., use_async_envs=False,
**make_env_kwargs)` and accepts `{suite: {task_id: vector_env}}`, a single vector env, or a
single `gym.Env`. In the default path (not `--env.use_native_batch`) it does not use the vector
envs it gets back. It takes their `env_fns`, closes them, and builds every env again inside its
own `LocalVectorEnv`. So the vector envs must be plain `SyncVectorEnv` or `AsyncVectorEnv`
(anything else raises), and each must hold exactly `n_envs` factories. Because the envs are
built and thrown away once, ClawGrabGym builds its simulator on the first `reset`. Task ids
may be strings; lerobot only uses them as dict keys and in output names such as
`clawgrab_reference`. `--env.task` names suites, not task ids, so it is left unset (or set
to `clawgrab`); the start rule is chosen with `make_env_kwargs={"start": ...}`. The CLI parses
`--env.make_env_kwargs='{"split": "test", "start": "reference"}'` into a dict.

**How `sim_settings` is read.** `sim_settings(task, **make_env_kwargs)` is called with the
suite name and must return a dict whose keys are a subset of `fps`, `control_mode`,
`semantics`, `state_names`, `action_names`, `robot_type` and `features`. An unknown key raises.
Missing keys default to fps 30, control mode `position`, semantics `envhub-v1` and empty
names. When `features` is given (`observation.*` shapes and `action`), lerobot describes the env
without building it and checks the built env against it, names and dtypes included. Images
are uint8; every other observation is float32. `control_mode` must be one of `position`,
`delta` or `eef_pose`.

**The env contract.** Observations are a `spaces.Dict`. `canonical_observation` maps `pixels`
(HWC uint8, 3 channels) to `observation.image`, `agent_pos` to `observation.state` and
`environment_state` to `observation.environment_state`. Any other ndarray key becomes
`observation.<key>` as float32, and non-arrays are dropped. The action space must be a 1-D
`Box`. lerobot casts actions to float32 and does not clip them. Episodes end on
`terminated or truncated`. lerobot also truncates at the env's `_max_episode_steps` (500 if it
has none), and it never steps a finished env again. Of the step info, lerobot keeps only
`is_success` (or `success`) and `metrics`, a dict of float values. It writes the value of each
metric at the done step into the per-episode entries of `eval_info.json`. Strings, arrays and
every other info key are lost. `LocalVectorEnv.reset` rejects reset options, so an episode can
only be chosen through its seed: an integer seed s gives env i the seed s + i, and lerobot-eval
passes `--seed + batch_index * batch_size + i`.

**The instruction.** After every reset and step `LocalVectorEnv` reads each env's
`task_description` attribute (else `task`, else the suite name). lerobot-eval passes the list
to the policy as `batch["task"]`. In the per-env path the string can differ per env and per
episode, and the test confirms that the policy receives each episode's own instruction. A
repository that defines `vector_env_fns` (one batched simulator) has a single
`task_description` for the whole batch, so ClawGrab does not define it.

**Policy type.** `eval_policy` requires a `PreTrainedPolicy`; a plain `nn.Module` is
rejected. `validate_checkpoint` compares the checkpoint's `input_features` with the env
descriptor, images channel first, and requires an `action` output feature of shape (3,).

## What an evaluation must record

The platform runs lerobot-eval. Its per-episode output must carry the fields below, so
results compare with the dataset and with each other. Each evaluated episode is one row with
the agreed fields: `schema_version` (1), `train_seed` (seed of the training run, null for the
scripted expert), `episode` (layout index within the split), `env_seed` (the episode seed,
`episode_seed(split, index)`, a uint64), `layout_id`, `test` (`reference_start` or
`random_start`), `delivered`, `length`, `max_length` (60), `end_reason` (`delivered`,
`wrong_square` or `time_limit`), `misses`, `slips`, `drops`, `wrong`, `ever_closed`,
`first_close_step` (-1 when the claw never closed), `holding_at_end`, `final_claw` (x, z),
`start_square` and `final_square` (x, z of the named square at the reset and at the end, x = -1
once delivered). The split and the policy (checkpoint path or Hub id and revision) belong on
every row or in the run's header.

lerobot-eval's own output gives `seed`, `success` and `sum_reward` per episode, and
`metrics` with `index`, `length`, `misses`, `slips`, `drops`, `wrong`, `ever_closed`,
`first_close_step`, `holding_at_end`, `delivered` and `end_reason_code` (0 delivered, 1
wrong_square, 2 time_limit). lerobot stores the metrics as float32, which is exact for these
small integers. The claw and square positions (`final_claw`, `start_square`, `final_square`)
do not reach the output, so a platform row lacks them unless the platform records them some
other way. `layout_id` comes from joining (split, `index`) to `eval/<split>.parquet`
(`layout_id` for the reference start, `layout_id_random` for the random start). `env_seed`
and `test` follow from the same row and the task id. `clawgrab.gym_env.episode_record` is
the reference implementation of the full row.

Results pair by `layout_id`. Two policies are compared episode by episode on the same
`layout_id`, and the reference and random starts of one layout share squares, target and
wording but differ in the start, so their `layout_id`s differ and they pair by
(`split`, `episode`). A delivered rate is reported per task id with n and a 95% interval, and
normalized with `reference_scores.json` (0 for the random policy, 1 for the scripted expert
with bins, same start).

**The `text` column.** The dataset's `text` feature (int64 word ids of the instruction,
padded to 5) has no counterpart in the env. lerobot-eval passes only the instruction string,
as `batch["task"]`. A policy trained on `text` must tokenize `batch["task"]` itself, with
`clawgrab.constants.WORD_ID` and padding to `L_TEXT`.
