# lerobot_policy_picovla

PicoVLA-D (`picovla_d`) and PicoVLA-C (`picovla_c`) as policies of LeRobot 0.7.1. With this package
installed, `lerobot-eval` and rollout sessions can load their checkpoints.

```bash
pip install "lerobot_policy_picovla @ git+https://github.com/pantelis/eng-ai-agents@<commit>#subdirectory=packages/lerobot_policy_picovla"
```

## Convert a checkpoint

The checkpoints on the Hub that the book pages load (such as `aegean-ai/picovla-d-clawgrab-bc`) hold only
the weights and the sizes of the network. LeRobot also needs the policy type and the processors:

```bash
python -m lerobot_policy_picovla.convert aegean-ai/picovla-c-clawgrab-bc out/picovla-c --revision v2 --set n_action_steps=4
```

`--set` changes a field of the configuration, such as `n_action_steps` (actions executed from each chunk
of PicoVLA-C) or `greedy` (PicoVLA-D). The command writes a folder and uploads nothing.

## Train on ClawGrab v6

Training needs the `clawgrab` package of this repository as well, and a GPU for the full settings.

Start by cloning the scripted expert. The command downloads the `expert` demonstrations of the dataset at
tag `v6`, takes 8,000 gradient steps of 512 samples, and writes a LeRobot checkpoint:

```bash
python -m lerobot_policy_picovla.train clone out/d-seed0 --policy picovla_d --seed 0
python -m lerobot_policy_picovla.train clone out/d-nofilm-seed0 --policy picovla_d --seed 0 --set use_film=false
python -m lerobot_policy_picovla.train clone out/c-seed0 --policy picovla_c --seed 0
```

The cloned policy can then practice in the environment. PPO and GRPO start from its checkpoint and get a
reward of 1 for delivering the named square:

```bash
python -m lerobot_policy_picovla.train ppo out/ppo-seed0 --start out/d-seed0 --seed 0
python -m lerobot_policy_picovla.train grpo out/grpo-seed0 --start out/d-seed0 --seed 0 --set group=16
```

`--set` changes a field of the policy's configuration (`clone`) or a setting of the algorithm (`ppo` and
`grpo`, listed in `reinforcement.py`). Next to the checkpoint, `training.json` records the settings, the
versions and the measurements.

PPO and GRPO practice on layouts of the train split that the demonstrations do not contain, and each
training seed has its own. They measure progress on the 200 validation layouts. Keep the 500 test layouts
for the final evaluation below, and train at least 5 seeds before you compare two policies.

`scripts/core_v6.sh SEED OUT` trains the eight core policies for one seed and scores each on the test layouts. Run it
from the `packages/` folder on a machine with one free GPU. It skips the steps that are already done.

## Evaluate

```bash
lerobot-eval --policy.path=out/picovla-c --env.type=envhub --env.hub_path=aegean-ai/clawgrab-env@<commit> \
  --env.task=clawgrab --env.make_env_kwargs='{"start": "reference", "split": "test"}' \
  --env.trust_remote_code=true --eval.n_episodes=500 --eval.batch_size=50 --seed=0
```

Always pass the seed: seeds 0 to 499 are the 500 test layouts. PicoVLA-C draws noise for a whole batch at
once, so its result also depends on the batch size.

The policies read the image and the instruction. An instruction with a word outside the vocabulary is
refused with an error.

## Tests

```bash
uv run pytest
```

The tests compare the networks with `eng_ai_agents.specialists.clawgrab` in this repository.
