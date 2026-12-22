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
