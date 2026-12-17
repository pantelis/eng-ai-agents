#!/bin/bash
# build_tasks.sh <folder>: write one Harbor task per scenario
set -euo pipefail
here=$(dirname "$(readlink -f "$0")"); out=$1
for scenario in nothing position light size dynamics; do
  task=$out/claw-$scenario
  rm -rf "${task:?}"; mkdir -p "$task"
  cp -r "$here"/harbor_task/{task.toml,instruction.md,environment,tests} "$task/"
  sed -i "s/SCENARIO\"/$scenario\"/; s/: SCENARIO$/: $scenario/" "$task/task.toml" "$task/environment/docker-compose.yaml"
  for place in environment/claw tests; do
    mkdir -p "$task/$place"
    cp "$here/harbor_task/claw.Dockerfile" "$task/$place/Dockerfile"
    cp -r "$here/../../src/eng_ai_agents" "$task/$place/"
  done
  echo 'COPY test.sh score.py /tests/' >> "$task/tests/Dockerfile"
  echo 'CMD ["python", "-m", "eng_ai_agents.orchestrator.server"]' >> "$task/environment/claw/Dockerfile"
  find "$task" -name __pycache__ -prune -exec rm -rf {} +
done
