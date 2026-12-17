"""One session of Claude Code with a claw machine that may have changed, and the score of what it submits.

    python agent_run.py <scenario> <seed>

LLM_URL is the address of an Anthropic-style API and LLM_MODEL the name of its model. CLAUDE is the command that
starts Claude Code. The results go to RAYRUN_OUTPUT.
"""

import json
import os
import pathlib
import shlex
import subprocess
import sys
import tempfile

from eng_ai_agents.orchestrator.scenarios import draw, score
from eng_ai_agents.specialists.base import load


TOOLS = ("read_card", "run", "look", "collect", "train", "compare", "adopt", "note", "submit")
ROLE = """You look after a claw machine. A small robot policy, called a specialist, moves the claw and has to deliver the \
square that the instruction names. You work only through the tools. The real machine may have changed since the specialist \
was trained. You cannot read its settings, and nobody will tell you what changed. You can train new versions in a simulator \
whose settings you choose. Every counter of the budget is fixed, and unused budget is worth nothing. Small batches \
mislead: with 100 episodes a rate is uncertain by about 10 points either way."""
JOB = """Check whether the real machine still works as well as the card says. If it does not, find out what differs, \
train new versions for it, compare them with the current one, and adopt the best. Keep improving while the budget lasts. \
Your score is the delivery rate of the current version on the real machine when you call submit, so finish by calling submit."""


def main(scenario: str, seed: int) -> None:
    """Run the session, score the submission and write result.json."""
    out = pathlib.Path(os.environ.get("RAYRUN_OUTPUT", "out")).resolve() / f"{scenario}-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    keep = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC", "CLAUDE"))}
    session = {"CLAW_SCENARIO": scenario, "CLAW_SEED": str(seed), "CLAW_FOLDER": str(out / "session")}
    with tempfile.TemporaryDirectory() as home:
        server = {
            "command": sys.executable,
            "args": ["-m", "eng_ai_agents.orchestrator.server"],
            "env": {**keep, **session},
        }
        config = pathlib.Path(home) / "mcp.json"
        config.write_text(json.dumps({"mcpServers": {"claw": server}}))
        env = keep | {
            "CLAUDE_CONFIG_DIR": home,
            "ANTHROPIC_BASE_URL": os.environ["LLM_URL"],
            "ANTHROPIC_AUTH_TOKEN": "none",
            "ANTHROPIC_SMALL_FAST_MODEL": os.environ["LLM_MODEL"],
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "12000",
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "44000",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "MCP_TIMEOUT": "600000",
            "MCP_TOOL_TIMEOUT": "7200000",
        }
        command = [
            *shlex.split(os.environ.get("CLAUDE", "claude")),
            "--bare",
            "-p",
            "--model",
            os.environ["LLM_MODEL"],
        ]
        command += ["--tools", "", "--strict-mcp-config", "--mcp-config", str(config), "--no-session-persistence"]
        command += ["--allowedTools", ",".join(f"mcp__claw__{t}" for t in TOOLS), "--max-turns", "80"]
        command += ["--output-format", "stream-json", "--verbose", "--system-prompt", ROLE, JOB]
        with (out / "transcript.jsonl").open("w") as log, (out / "errors.txt").open("w") as errors:
            code = subprocess.run(
                command, env=env, cwd=home, stdout=log, stderr=errors, stdin=subprocess.DEVNULL, check=False
            ).returncode
    submission = out / "session" / "submission.json"
    adopted = [json.loads(line) for line in (out / "session" / "events.jsonl").read_text().splitlines()]
    current = [e["arguments"]["version"] for e in adopted if e["tool"] == "adopt"]
    version = json.loads(submission.read_text())["version"] if submission.exists() else (current or ["picovla-d"])[-1]
    rates = score(load(out / "session" / "versions" / version), draw(scenario, seed), seed=987_000 + seed)
    result = {"method": "claude-code", "scenario": scenario, "seed": seed, "version": version, **rates}
    result |= {"submitted": submission.exists(), "exit_code": code, "calls": [e["tool"] for e in adopted]}
    result["budget_left"] = adopted[-1]["result"]["budget_left"] if adopted else None
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
