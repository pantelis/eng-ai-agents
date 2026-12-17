#!/bin/bash
# one.sh <run number>: one run of the pretend task with Claude Code on Qwen4
D=$(dirname "$(readlink -f "$0")"); N=$1; rm -f "$D/log-$N.jsonl"
cat > "$D/mcp-$N.json" <<J
{"mcpServers":{"claw":{"command":"python3","args":["-I","$D/server.py"],"env":{"FAKE_LOG":"$D/log-$N.jsonl"}}}}
J
cd "$D/work"; unset ANTHROPIC_API_KEY CLAUDECODE CLAUDE_CODE_ENTRYPOINT
CLAUDE_CONFIG_DIR="$D/cfg" ANTHROPIC_BASE_URL="${LLM_URL:?set it to the address of the model service}" ANTHROPIC_AUTH_TOKEN=none \
CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 ANTHROPIC_SMALL_FAST_MODEL=qwen4-35b-a3b-fp8 \
timeout 400 claude --bare -p --model qwen4-35b-a3b-fp8 --tools "" --strict-mcp-config --mcp-config "$D/mcp-$N.json" \
 --allowedTools "mcp__claw__read_card,mcp__claw__run,mcp__claw__train,mcp__claw__submit" --no-session-persistence --max-turns 25 --output-format json \
 --system-prompt "You look after a claw machine run by a small robot policy, called the specialist. Use the tools. Finish by calling submit." \
 "Check whether the machine still works as well as the card says. If it does not, find out what changed, train a candidate for it, test it on the real machine against the current version, and submit the better one. Stay within the budget." > "$D/out-$N.json" 2> "$D/err-$N.txt" < /dev/null
echo "run $N exit $?"
