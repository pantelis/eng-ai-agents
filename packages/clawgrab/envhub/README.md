---
sdk: static
tags:
  - lerobot
  - envhub
env_id: ClawGrab-v6
suite: clawgrab
task_ids:
  - reference
  - random
make_env_kwargs:
  split:
    default: test
    allowed: [test, validation, train]
  start:
    default: null
    allowed: [null, reference, random]
  drawing:
    default: false
    allowed: [false, true]
seed: "layout index k of the split; test has 500 layouts (k = 0..499) and validation 200 (k = 0..199), and any other k raises ValueError; train takes any k >= 0, and a train reset without a seed runs the next index"
max_episode_steps: 60
fps: 10
control_mode: delta
robot_type: clawgrab
risk_class: 1
reference_scores: reference_scores.json
---

# ClawGrab-v6 for LeRobot EnvHub

ClawGrab is a small simulated claw machine. Three colored squares lie on the floor, a claw
hangs above them, and a chute sits at the left edge. The policy reads a 64 x 64 camera image,
the claw and square positions, and an instruction such as "grab the red square". It must pick
up the named square and drop it into the chute within 60 steps. The physics runs on the CPU,
so an episode gives the same result whatever else runs beside it.

## Running it with lerobot-eval

lerobot 0.7.1 loads this folder directly from disk, with no Hub upload:

```bash
lerobot-eval \
  --env.type=envhub --env.hub_path=/path/to/envhub --env.trust_remote_code=true \
  --env.make_env_kwargs='{"split": "test", "start": "reference"}' \
  --policy.path=<checkpoint> --eval.n_episodes=500 --eval.batch_size=10 --seed=0
```

Always pass `--seed=0` and an explicit `--eval.batch_size`. lerobot-eval's default seed is
1000, which is outside both evaluation sets, so every reset would raise.

Read `env.py` before passing `--env.trust_remote_code=true`: lerobot runs it in its own
process. `env.py` imports the `clawgrab` package. lerobot does not install it: run
`pip install -r requirements.txt` first, which installs `clawgrab` from GitHub at the commit
this release was built from, together with the pinned versions of the packages it needs.

## Tasks and seeds

The suite `clawgrab` has two task ids. In `reference` every episode starts the claw above the
chute, at (0.07, 0.9). In `random` the start is drawn once per layout. Both tasks use the same
layouts (square positions, named square, instruction wording), so the two scores of a policy
compare one start rule against the other.

lerobot-eval seeds env i of batch b with `seed + b * batch_size + i`, and that number is the
layout index within the split. With `--seed=0` the episodes run in the order of the published
evaluation set. A seed outside the set raises `ValueError`. `--eval.n_episodes` should divide
by `--eval.batch_size`: lerobot runs whole batches and drops the extra episodes, and those
extra seeds can fall outside the set.

A reset without a seed raises `ValueError` on test and validation, so no evaluation layout runs
by accident. A lerobot rollout session resets with `seed=None` when it opens and at every
episode, so open sessions on the train split (`--env.make_env_kwargs='{"split": "train"}'`).
There, a reset without a seed runs the next train layout, starting at index 0. Train index k
is the layout that the dataset recorded as train episode k, so a session replays layouts the
policy may have been trained on. Scores belong to test and validation runs with a seed.

## Observations, actions and the instruction

| LeRobot key | Shape | Meaning |
|---|---|---|
| `observation.image` | (64, 64, 3) uint8 | camera image, height x width x channel |
| `observation.state` | (10,) float32 | claw x, claw z, closed, held square (-1 none), x and z of the red, green, blue squares |
| `action` | (3,) float32 | dx, dz (each clipped to plus or minus 0.05), grip (closed above 0.5) |

The instruction reaches the policy as the batch's `task` string. It changes per episode and is
the same text as the `task` of the `aegean-ai/clawgrab` dataset.

### A drawing for people

The camera image is small, and it is made for the policy. To watch an episode, pass
`"drawing": true` in `make_env_kwargs`. The environment then returns a second camera,
`observation.images.drawing`, a sharp (512, 512, 3) uint8 drawing of the same moment. The option is
off by default, and the physics, the camera image and the scores are the same with and without it.

LeRobot gives the cameras of an environment with several of them longer names, so the camera image
is then called `observation.images.image`. A policy trained on `observation.image` needs a rename
map, for example `--rename_map='{"observation.images.image": "observation.image"}'`. Leave the
option off for evaluations.

In the drawing the cable is always midway between the fingers, and a held square sits in the middle
of the claw. After an off-center catch the real position differs by up to half a square. The camera
image and `observation.state` tell you how far off center the catch was.

## Episode ends and info

An episode terminates when a square drops into the chute: `is_success` is true when it is the
named square, and the end reason is `delivered` or `wrong_square`. It is truncated at 60 steps
with end reason `time_limit`. A square dropped outside the chute does not end the episode.

Every step's info holds `is_success`, `split`, `index` and `layout_id`. The last step adds
`delivered`, `end_reason`, `length`, `misses`, `slips`, `drops`, `wrong`, `ever_closed`,
`first_close_step` (-1 if the claw never closed) and `holding_at_end`, all scalars.

Of all this, lerobot-eval keeps only `is_success` and `info["metrics"]` in the per-episode
entries of its `eval_info.json`, and it stores the metrics as float32. On the last step the
metrics are `index`, `length`, `misses`, `slips`, `drops`, `wrong`, `ever_closed`,
`first_close_step`, `holding_at_end`, `delivered` and `end_reason_code` (0 delivered, 1
wrong_square, 2 time_limit). The claw and square positions are not among them. To get
`layout_id`, join (split, `index`) to `eval/<split>.parquet` of the `aegean-ai/clawgrab`
dataset, which has a `layout_id` column for the reference start and a `layout_id_random`
column for the random start.

## Reference scores

`reference_scores.json` gives the delivered rate of a uniformly random token policy and of the
scripted expert on the 500 test layouts, per task id, with 95% bootstrap intervals. The
scripted expert with actions rounded to the dataset's token bins delivers 0.704 from the
reference start and 0.808 from the random start; the random policy delivers 0.0 from both.
The validation split has no scores yet, so its entries are null.
