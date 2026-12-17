# Specialist experiments

Checks and small experiments behind `eng_ai_agents.specialists`.

## Can Qwen4 drive an agent through Claude Code? (2026-12-16)

`pretend_machine/` is a stand-in claw machine: an MCP server with the tools `read_card`, `run`, `train` and
`submit`, and no physics. Its light has dropped, and the agent is not told. `one.sh <number>` runs Claude Code on
Qwen4-35B-A3B, served by vLLM on the Ray cluster.

| Check | Result over 10 runs |
|---|---|
| Finished and submitted a version | 10 |
| Trained for darker light in the first attempt | 10 |
| Submitted a version that is better than the original | 10 |
| Broke the limit on training steps, then corrected itself | 2 |
| Seconds per run, with the model loaded | 33 to 71 |

The versions it submitted would deliver 50% to 70% of the time. The original delivers about 25%, and 70% is the
best possible. The agent judged most versions on 100 to 150 episodes, where chance moves a rate by 8 to 10 points.
One run never tried a middle setting and ended at 50%. The machine was easy: one thing changed, and the card listed
the usual brightness. Loading the model took almost 7 minutes.

## Does Harbor run on the cluster? (2026-12-16)

Yes, from inside a rayrun job, with Harbor 0.28.0 on Python 3.12.

| Task | Agent | Node | Reward |
|---|---|---|---|
| `hello-world` | Harbor's oracle | cpu-node-1 | 1 |
| `hello-cuda` | Harbor's oracle | gpu-node-2 | 1 |
| `hello-world` on the image `node:22-bookworm` | Claude Code on Qwen4 | cpu-node-1 | 1 |

A container on gpu-node-2 reached the Qwen4 service. Claude Code failed to install in the original `hello-world`
image, because Ubuntu's server no longer had the packages. An image that already holds Node avoids this.

    harbor run -p <task> -a claude-code -m qwen4-35b-a3b-fp8 \
      --ae ANTHROPIC_BASE_URL=$LLM_URL --ae ANTHROPIC_AUTH_TOKEN=none \
      --ae CLAUDE_CODE_MAX_OUTPUT_TOKENS=12000

`LLM_URL` is the address of the model service.

## Does the package match the pages? (2026-12-16)

500 episodes each, delivery in percent.

| What | Package | Pages |
|---|---|---|
| Expert: usual, position, light, size, dynamics | 70.8, 82.6, 70.8, 74.2, 47.6 | 70.8, 86.6, 70.8, 74.0, 49.4 |
| PicoVLA-D, usual and random start | 66.0, 3.8 | 66, 5 |
| PicoVLA-C, usual and random start, by actions per chunk | 45.0 to 52.6, 9.0 to 12.0 | 42 to 54, 7 to 10 |
| GRPO, G = 4, 400,000 steps | 85.4, 81.6, 82.8 (3 seeds) | 87 (1 run) |

## Harbor's dashboard and server

https://harbor.aegeanai.com shows the Harbor runs of the cluster, also while they run. It only reads, and it needs a login.

`harbor.sh start` starts Harbor's own server on this machine, with two dashboards. They listen on 127.0.0.1 only, send no
usage data, and stop when the machine restarts. **New Job** there runs containers on this machine, outside Ray, so use rayrun
for real work. "Sign in" and "Upload" send results to Harbor's public Hub.

## Does a label on failed episodes help? (2026-12-16)

`mistake_label.py`, five seeds, 1,500 expert episodes and 8,000 gradient steps each, 500 test episodes on the usual
machine. Delivery in percent.

| Training data | Mean | Seeds |
|---|---|---|
| Delivered episodes only | 62.2 | 64.2, 73.0, 32.6, 69.0, 72.0 |
| All episodes, no label | 55.7 | 56.4, 48.6, 54.6, 55.8, 63.0 |
| All, with the label, run with `mistake=False` | 67.3 | 68.6, 65.6, 66.0, 65.8, 70.6 |
| The same models, run with `mistake=True` | 36.8 | 30.6, 38.8, 41.0, 37.6, 36.2 |
| The same models, run without the label | 53.6 | 49.4, 52.4, 56.0, 55.2, 55.2 |

The label steers the policy in every seed, and it recovers the loss that unlabeled failures cause. Against delivered
episodes only, it is better in two seeds and worse in three. The higher mean comes from seed 2, where that policy
failed to learn the colors (107 wrong squares).

## Can the agent repair a specialist? (2026-12-16)

Five scenarios change one thing about the claw machine, or nothing: start position, light, square size, dynamics.
The agent is not told which. It works through the tools of `eng_ai_agents.orchestrator.server`, and Harbor scores the
version it submits on 500 hidden episodes. `rivals_run.py` runs fixed scripts on the same scenarios and budget.

| Script | What it does |
|---|---|
| `unchanged` | Keeps PicoVLA-D |
| `always_grpo` | Trains with GRPO on the usual machine |
| `always_randomize` | Clones the expert on every kind of change |
| `random_recipe` | Clones or runs GRPO on one kind of change, both drawn at random |
| `told` | Knows the change: clones the expert on it, then GRPO |

To run the agent on one scenario inside a rayrun job, with `LLM_URL`, `LLM_MODEL` and `CLAW_SEED` set:

    build_tasks.sh tasks && harbor_run.sh light

A long session has to stay inside the model's 32,768 tokens. `harbor_run.sh` sets the two limits that Claude Code
needs for this and explains them.

A version may be adopted after at least 100 episodes, when its gain is above 2.3 standard errors and it has lost at
most 10 points on the usual machine since the start. The scripts skip this check. The agent may also start from
PicoVLA-C, and the scripts start from PicoVLA-D only.
