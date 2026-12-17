"""Claude Code for Harbor with a short starting prompt, for a model with a small context."""

from typing import Annotated

from harbor.agents.installed.claude_code import ClaudeCode, ClaudeCodeOptions
from harbor.agents.options import Cli


class LeanOptions(ClaudeCodeOptions):
    """Adds the file that lists the task's tools, which Claude Code needs on its command line in simple mode."""

    mcp_config: Annotated[str | None, Cli("--mcp-config")] = "/logs/agent/sessions/.claude.json"


class LeanClaude(ClaudeCode):
    """Harbor's Claude Code agent with LeanOptions. Run it with CLAUDE_CODE_SIMPLE=1."""

    options_model = LeanOptions
