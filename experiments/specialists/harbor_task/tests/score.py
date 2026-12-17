"""Score the submitted version on machines that the agent never saw."""

import json
import os
import pathlib

from eng_ai_agents.orchestrator.scenarios import draw, examine
from eng_ai_agents.specialists.base import load


session, seed = pathlib.Path("/session"), int(os.environ["CLAW_SEED"])
submission = session / "submission.json"
events = [json.loads(line) for line in (session / "events.jsonl").read_text().splitlines()]
adopted = [e["arguments"]["version"] for e in events if e["tool"] == "adopt"]
version = json.loads(submission.read_text())["version"] if submission.exists() else ["picovla-d", *adopted][-1]
reports = examine(load(session / "versions" / version), draw(os.environ["CLAW_SCENARIO"], seed), seed=987_000 + seed)
reward = {"reward": reports["changed"].rate, "usual": reports["usual"].rate, "submitted": float(submission.exists())}
reward["tool_calls"] = float(len(events))
pathlib.Path("/logs/verifier/reward.json").write_text(json.dumps(reward))
print(version, reward)
for name, report in reports.items():
    print(name, report.rate, report.failures, "brightness", round(report.measurements["brightness"], 3))
