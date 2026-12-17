"""Every script on one scenario: python rivals_run.py <scenario> <seed> [script ...]. The results go to RAYRUN_OUTPUT."""

import json
import os
import pathlib
import sys
import time

from eng_ai_agents.orchestrator.harness import Harness
from eng_ai_agents.orchestrator.rivals import RIVALS, generator
from eng_ai_agents.orchestrator.scenarios import draw, score
from eng_ai_agents.specialists.clawgrab.published import published


def main(scenario: str, seed: int, names: list[str]) -> None:
    """Run and score the named scripts one after the other; without names, all of them."""
    out, hidden = pathlib.Path(os.environ.get("RAYRUN_OUTPUT", "out")), draw(scenario, seed)
    for name in names or RIVALS:
        script = RIVALS[name]
        start = time.time()
        folder = out / f"{scenario}-{seed}" / name
        harness = Harness(folder / "session", hidden, {"picovla-d": published("picovla-d")}, "picovla-d", seed=seed)
        version = script(harness, hidden, generator(scenario, seed))
        harness.finish(version, name)
        rates = score(harness.versions[version], hidden, seed=987_000 + seed)
        result = {"method": name, "scenario": scenario, "seed": seed, **rates, "budget_left": harness.budget.left()}
        result["seconds"] = round(time.time() - start)
        (folder / "result.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
