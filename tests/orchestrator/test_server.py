"""The agent's view: the tools through a real MCP client."""

import asyncio
import json
import pathlib

import pytest
from mcp import Client

from eng_ai_agents.orchestrator.harness import Harness
from eng_ai_agents.orchestrator.server import check_machine, serve
from eng_ai_agents.specialists.clawgrab.machine import Settings

from .test_harness import LIMITS, pico


TOOLS = {"read_card", "run", "look", "collect", "train", "compare", "adopt", "note", "submit"}


@pytest.fixture
def harness(tmp_path):
    return Harness(
        tmp_path,
        Settings(light=(-0.73, -0.73)),
        {"picovla-d": pico(0)},
        "picovla-d",
        limits=LIMITS,
        device="cpu",
        usual_episodes=10,
    )


def test_a_session_through_the_client(harness):
    async def session():
        async with Client(serve(harness)) as client:
            tools = (await client.list_tools()).tools
            out = [
                await client.call_tool("read_card", {}),
                await client.call_tool("look", {"version": "current", "episodes": 10}),
                await client.call_tool("run", {"version": "current", "episodes": 500}),
                await client.call_tool("collect", {"steps": 600, "light": [-1, 0]}),
                await client.call_tool(
                    "train", {"recipe": "clone", "version": "current", "demos": ["demos-1"], "gradient_steps": 10}
                ),
                await client.call_tool("submit", {"reason": "done"}),
            ]
            return tools, out

    tools, out = asyncio.run(session())
    assert {t.name for t in tools} == TOOLS
    assert [bool(r.is_error) for r in out] == [False, False, True, False, False, False]
    text = [r.content[0].text for r in out]
    assert "only 190 are left" in text[2]
    assert json.loads(text[4])["version"] == "v1"
    assert not any("0.73" in t for t in text)
    assert not any("0.73" in t.model_dump_json() for t in tools)


def test_parallel_calls_run_one_at_a_time(harness):
    async def session():
        async with Client(serve(harness)) as client:
            call = client.call_tool("run", {"version": "current", "episodes": 90})
            other = client.call_tool("run", {"version": "current", "episodes": 90})
            third = client.call_tool("run", {"version": "current", "episodes": 90})
            return await asyncio.gather(call, other, third)

    results = asyncio.run(session())
    assert sorted(bool(r.is_error) for r in results) == [False, False, True]
    assert harness.budget.left()["machine_episodes"] == 20


def test_an_unexpected_failure_is_reported_without_details(harness, monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError("light -0.73")

    monkeypatch.setattr(harness, "run", fail)

    async def session():
        async with Client(serve(harness)) as client:
            return await client.call_tool("run", {"version": "current", "episodes": 10})

    result = asyncio.run(session())
    assert result.is_error
    assert "RuntimeError" in result.content[0].text
    assert "0.73" not in result.content[0].text


def test_the_machine_is_checked_before_the_session(harness):
    before = harness.budget.left()
    check_machine(harness.versions["picovla-d"], device="cpu")
    assert harness.budget.left() == before


def test_a_dead_simulator_stops_the_server(harness, monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError("no kernel image is available for execution on the device")

    monkeypatch.setattr("eng_ai_agents.orchestrator.server.run", fail)
    with pytest.raises(RuntimeError):
        check_machine(harness.versions["picovla-d"], device="cpu")


def test_the_container_gets_the_card_of_the_job():
    here = pathlib.Path(__file__).parents[2] / "experiments/specialists"
    compose = (here / "harbor_task/environment/docker-compose.yaml").read_text()
    assert 'device_ids: ["${CLAW_GPU:?' in compose
    assert "count:" not in compose
    assert "CLAW_GPU=" in (here / "harbor_run.sh").read_text()
