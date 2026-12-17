#!/bin/bash
# harbor_run.sh <scenario>: one Harbor trial of Claude Code on a scenario, inside a rayrun job.
# LLM_URL, LLM_MODEL and CLAW_SEED come from the job's environment. The tasks come from build_tasks.sh.
# The model holds 32,768 tokens. Claude Code compacts about 13,000 tokens plus one full reply before the declared
# size, so 44,000 with replies of up to 12,000 tokens makes it compact near 19,000, and the longest reply still fits.
# The claw machine's container gets the GPU that Ray gave to the job. A node can have more than one.
set -euo pipefail
export CLAW_GPU="${CLAW_GPU:-${CUDA_VISIBLE_DEVICES:?no GPU was assigned}}"
export HARBOR_TELEMETRY=0
builtin="Agent,Bash,Edit,Glob,Grep,LSP,Monitor,NotebookEdit,Read,Skill,Task,TodoWrite,ToolSearch,WebFetch,WebSearch,Write"
PYTHONPATH=$(dirname "$(readlink -f "$0")") uvx --python 3.12 harbor==0.28.0 run -p "tasks/claw-$1" -a lean_claude:LeanClaude -m "$LLM_MODEL" \
  --ak disallowed_tools="$builtin" --ak max_turns=80 \
  --ae ANTHROPIC_BASE_URL="$LLM_URL" --ae ANTHROPIC_AUTH_TOKEN=none --ae ANTHROPIC_SMALL_FAST_MODEL="$LLM_MODEL" \
  --ae CLAUDE_CODE_SIMPLE=1 --ae CLAUDE_CODE_MAX_CONTEXT_TOKENS=44000 \
  --ae CLAUDE_CODE_MAX_OUTPUT_TOKENS=12000 --ae CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
  --ae MCP_TIMEOUT=600000 --ae MCP_TOOL_TIMEOUT=7200000 \
  -o "${RAYRUN_OUTPUT:-out}/claw-$1" --yes
