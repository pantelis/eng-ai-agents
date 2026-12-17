"""Does a label on failed episodes help PicoVLA-D? A small test of the idea behind the metadata of pi0.7.

Every seed records 1,500 expert episodes on the usual machine and trains three policies on them:
the delivered episodes only, every episode without a label, and every episode with the label mistake.
"""

import json
import os
import pathlib
from dataclasses import fields, replace

import torch

from eng_ai_agents.specialists.clawgrab.machine import USUAL, ClawGrab
from eng_ai_agents.specialists.clawgrab.pico_d import PicoD, PicoVLAD
from eng_ai_agents.specialists.clawgrab.recipes import clone, record
from eng_ai_agents.specialists.clawgrab.run import run


EPISODES, STEPS, SEEDS, TEST = 1500, 8000, 5, 500
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    """Train and test every arm, and write mistake_label.json after every seed."""
    out, results = pathlib.Path(os.environ.get("RAYRUN_OUTPUT", ".")) / "mistake_label.json", []
    for seed in range(SEEDS):
        every = record(ClawGrab(EPISODES, seed=1 + seed), seed, None)
        kept = replace(
            every, **{f.name: getattr(every, f.name)[every.delivered] for f in fields(every) if f.name != "sim_steps"}
        )
        plain, labeled = PicoD(PicoVLAD().to(DEV)), PicoD(PicoVLAD(fields=("mistake",)).to(DEV))
        arms = {
            "successes only": (clone(plain, [kept], STEPS, seed=seed, fresh=True), [{}]),
            "all, no label": (clone(plain, [every], STEPS, seed=seed, fresh=True), [{}]),
            "all, with label": (
                clone(labeled, [every], STEPS, seed=seed, fresh=True),
                [{"mistake": False}, {"mistake": True}, {}],
            ),
        }
        for name, (trained, contexts) in arms.items():
            for context in contexts:
                report = run(trained.specialist, USUAL, TEST, seed=123, **context)
                results.append(
                    {
                        "seed": seed,
                        "arm": name,
                        "context": context,
                        "steps": trained.specialist.card.recipe["labeled_steps"],
                        **report.to_dict(),
                    }
                )
                print(seed, name, context, f"{100 * report.rate:.1f}", report.failures, flush=True)
        out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
