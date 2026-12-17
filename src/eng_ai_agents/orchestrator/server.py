"""The tools of the harness as an MCP server.

Run it with python -m eng_ai_agents.orchestrator.server. The environment variables CLAW_SCENARIO and CLAW_SEED
choose the hidden change, CLAW_FOLDER is where versions and the event log go, and CLAW_TRANSPORT is stdio
or streamable-http. Over HTTP, CLAW_ADDRESS is the address to listen on and CLAW_HOSTS the accepted host names.
"""

from __future__ import annotations

import functools
import os
import threading
import traceback
from collections.abc import Callable
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field

from ..specialists.base import Specialist
from ..specialists.clawgrab.machine import USUAL
from ..specialists.clawgrab.run import run
from .harness import MOST_STEPS, Harness


Version = Annotated[str, Field(description='name of a version, or "current"')]
MachineEpisodes = Annotated[int, Field(ge=1, description="episodes on the real machine; they come off the budget")]
SimSteps = Annotated[int, Field(ge=0, description="simulator steps to use at most; one episode takes about 35")]
Pair = Annotated[list[float], Field(min_length=2, max_length=2)]
Position = Annotated[Pair, Field(description="claw start: [0, 0] usual, [1, 1] random place in every episode")]
Light = Annotated[
    Pair, Field(description="range within [-1.5, 1.5]; brightness is multiplied by 1 - 0.5 |u|, and u also tints")
]
Size = Annotated[Pair, Field(description="range within [-1.5, 1.5]; square width is multiplied by 1 + 0.25 u")]
Dynamics = Annotated[
    Pair, Field(description="range within [-1.5, 1.5]; |u| makes the claw slower, with more slip and more carry-over")
]
Stacked = Annotated[float, Field(ge=0, le=1, description="share of episodes with the named square on another one")]
UsualShare = Annotated[float, Field(ge=0, le=1, description="share of episodes that keep the usual claw start")]
USUAL_RANGE = [0.0, 0.0]


def serve(harness: Harness) -> MCPServer:
    """An MCP server for one session.

    Args:
        harness: the session.

    Returns:
        the server, not yet running.
    """
    server, lock = MCPServer("claw"), threading.Lock()

    def tool(f: Callable[..., dict[str, Any]]) -> None:
        """Register a tool; calls run one at a time, because they share the budget and the GPU."""

        @functools.wraps(f)
        def one_at_a_time(*args: Any, **kwargs: Any) -> dict[str, Any]:
            with lock:
                try:
                    return f(*args, **kwargs)
                except (ValueError, TypeError) as error:  # refused calls; the agent has to read why
                    raise ToolError(str(error)) from error
                except Exception as error:  # the message could show the hidden change, so only the type goes out
                    traceback.print_exc()
                    kind = type(error).__name__
                    raise ToolError(f"the call failed inside the harness ({kind}); it cost no episodes") from error

        server.tool()(one_at_a_time)

    @tool
    def read_card(version: Version = "current") -> dict[str, Any]:
        """Read what a version can do, its measured delivery rates, the list of versions, the notes and the budget."""
        return harness.read_card(version)

    @tool
    def run(version: Version, episodes: MachineEpisodes) -> dict[str, Any]:
        """Run a version on the real machine. Returns the delivery rate with its 95% interval, and how episodes failed."""
        return harness.run(version, episodes)

    @tool
    def look(version: Version, episodes: MachineEpisodes) -> dict[str, Any]:
        """Measure the real machine during some episodes (20 are enough), next to the same numbers of the usual machine."""
        return harness.look(version, episodes)

    @tool
    def collect(
        steps: SimSteps,
        position: Position = USUAL_RANGE,
        light: Light = USUAL_RANGE,
        size: Size = USUAL_RANGE,
        dynamics: Dynamics = USUAL_RANGE,
        stacked: Stacked = 0.0,
        usual_share: UsualShare = 0.0,
    ) -> dict[str, Any]:
        """Record demonstrations of the scripted expert in the simulator, with machines drawn from the ranges you choose."""
        return harness.collect(steps, position, light, size, dynamics, stacked, usual_share)

    @tool
    def train(
        recipe: Annotated[
            Literal["clone", "dagger", "ppo", "grpo"],
            Field(
                description="clone: copy recorded demonstrations. dagger: copy the expert on states the version "
                "reaches. ppo, grpo: reinforcement learning, which needs a version that already succeeds sometimes"
            ),
        ],
        version: Version,
        demos: Annotated[list[str], Field(description="for clone: names that collect returned")] = [],  # noqa: B006
        gradient_steps: Annotated[
            int, Field(ge=0, le=MOST_STEPS, description="for clone and dagger: total of this call, 8000 is usual")
        ] = 0,
        fresh: Annotated[bool, Field(description="for clone: start from new weights")] = False,
        sim_steps: SimSteps = 0,
        rounds: Annotated[int, Field(ge=1, le=10, description="for dagger")] = 3,
        position: Position = USUAL_RANGE,
        light: Light = USUAL_RANGE,
        size: Size = USUAL_RANGE,
        dynamics: Dynamics = USUAL_RANGE,
        stacked: Stacked = 0.0,
        usual_share: UsualShare = 0.0,
    ) -> dict[str, Any]:
        """Train a new version from an existing one. The ranges set the simulator of dagger, ppo and grpo."""
        return harness.train(
            recipe,
            version,
            demos=demos,
            gradient_steps=gradient_steps,
            fresh=fresh,
            sim_steps=sim_steps,
            rounds=rounds,
            position=position,
            light=light,
            size=size,
            dynamics=dynamics,
            stacked=stacked,
            usual_share=usual_share,
        )

    @tool
    def compare(
        version: Version,
        episodes: Annotated[int, Field(ge=1, description="episodes of each version, so the cost is twice this")],
    ) -> dict[str, Any]:
        """Test a version against the current one on the same episodes of the real machine, and on the usual machine.

        Repeated calls add up. A version may be adopted after at least 100 episodes, if its gain is larger than the
        noise and it has lost at most 10 points on the usual machine since the start of the session.
        """
        return harness.compare(version, episodes)

    @tool
    def adopt(version: Version) -> dict[str, Any]:
        """Make a version the current one. This works only after compare said that it may be adopted."""
        return harness.adopt(version)

    @tool
    def note(text: str) -> dict[str, Any]:
        """Keep a note for later. After an adoption, earlier notes are marked as unverified."""
        return harness.note(text)

    @tool
    def submit(reason: str) -> dict[str, Any]:
        """Hand in the current version and end the session."""
        return harness.submit(reason)

    return server


def check_machine(specialist: Specialist, device: str | None = None) -> None:
    """Play two episodes on the usual machine, so that a broken GPU ends the job before the session starts.

    Args:
        specialist: any version.
        device: where the machines run; by default the GPU when there is one.
    """
    run(specialist, USUAL, episodes=2, seed=0, device=device)


def main() -> None:
    """Serve one session with the published specialists."""
    from ..specialists.clawgrab.published import published
    from .scenarios import draw

    seed = int(os.environ["CLAW_SEED"])
    versions = {name: published(name) for name in ("picovla-d", "picovla-c")}
    check_machine(versions["picovla-d"])
    hidden = draw(os.environ["CLAW_SCENARIO"], seed)
    harness = Harness(os.environ["CLAW_FOLDER"], hidden, versions, "picovla-d", seed=seed)
    server = serve(harness)
    if os.environ.get("CLAW_TRANSPORT", "stdio") == "stdio":
        server.run("stdio")
    else:  # the name of the service in a container network is not a known host, so the caller has to allow it
        hosts = os.environ.get("CLAW_HOSTS", "127.0.0.1:8000,localhost:8000").split(",")
        security = TransportSecuritySettings(allowed_hosts=hosts)
        address = os.environ.get("CLAW_ADDRESS", "127.0.0.1")
        server.run("streamable-http", host=address, transport_security=security, session_idle_timeout=None)


if __name__ == "__main__":
    main()
