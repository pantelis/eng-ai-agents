#!/bin/bash
# Train and score the core ClawGrab v6 policies for one training seed, on one GPU.
#
# Usage, from the packages/ folder of the repository: core_v6.sh SEED OUT
# OUT gets one folder per policy with the checkpoint, training.json and the scores eval-reference and
# eval-random on the 500 test layouts. A finished step is skipped, so a stopped run can continue.
# ENVHUB is the environment Space. The variables CLONE, PPO, GRPO, CLONE32K, PPO400K, GRPO4,
# EPISODES and BATCH shorten a trial run.
set -euo pipefail
seed=${1:?usage: core_v6.sh SEED OUT} out=${2:?usage: core_v6.sh SEED OUT}
envhub=${ENVHUB:-aegean-ai/clawgrab-env@e5039c9ca61b95748a6ef9b74ef1b3e150b72413}
# clawgrab pins torch 2.15.0, whose CUDA build may need a newer driver than the 580 of gpu-node-1 and
# gpu-node-2. The check below stops the run instead of training on the CPU. The packages are editable
# because uv can reuse an older build of a local folder. --isolated keeps out the packages of the Python
# environment that a Ray worker has on its PATH.
run=(uv run --isolated --no-project --python 3.12
     --with-editable ./lerobot_policy_picovla --with-editable ./clawgrab
     --with "lerobot[dataset,evaluation]==0.7.1")
train=("${run[@]}" python -m lerobot_policy_picovla.train)
mkdir -p "$out"

[ -n "${CPU:-}" ] || "${run[@]}" python -c "import torch; assert torch.cuda.is_available(), 'no usable GPU'"

step() {  # step NAME ARGUMENTS...: train into OUT/NAME, unless it is there
  local name=$1; shift
  [ -f "$out/$name/training.json" ] || "${train[@]}" "$1" "$out/$name" --seed "$seed" "${@:2}"
}
# shellcheck disable=SC2086  # the variables hold several options
{
  step film clone --policy picovla_d ${CLONE:-}
  step nofilm clone --policy picovla_d --set use_film=false ${CLONE:-}
  step picovla-c clone --policy picovla_c ${CLONE:-}
  step ppo ppo --start "$out/film" ${PPO:---set max_steps=819200 --set lr=3e-5}
  step grpo grpo --start "$out/film" ${GRPO:---set group=16}
  # the settings behind the numbers of the PicoVLA-C and GRPO pages: a longer and wider PicoVLA-C, and PPO and
  # GRPO with the same learning rate and number of simulator steps
  step picovla-c-32k clone --policy picovla_c ${CLONE32K:---updates 32000 --set d_act=256}
  step ppo-400k ppo --start "$out/film" ${PPO400K:-}
  step grpo-g4 grpo --start "$out/film" ${GRPO4:---set group=4}
}

for name in film nofilm picovla-c ppo grpo picovla-c-32k ppo-400k grpo-g4; do
  for start in reference random; do
    scores=$out/$name/eval-$start
    [ -f "$scores/eval_info.json" ] && continue
    "${run[@]}" lerobot-eval --policy.path="$out/$name" --env.type=envhub --env.hub_path="$envhub" \
      --env.task=clawgrab --env.trust_remote_code=true \
      --env.make_env_kwargs="{\"split\": \"test\", \"start\": \"$start\"}" \
      --eval.n_episodes="${EPISODES:-500}" --eval.batch_size="${BATCH:-50}" --seed=0 --output_dir="$scores"
  done
done
