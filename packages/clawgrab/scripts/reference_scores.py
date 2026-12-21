"""Compute the ClawGrab reference scores and write reference_scores.json.

The file goes to $RAYRUN_OUTPUT/reference_scores.json (or --out DIR). It scores a uniformly random
token policy, the scripted expert with token bins and the scripted expert with exact moves on the
test layouts, from the reference start and the random start. Copy the fetched file to
src/clawgrab/reference_scores.json.

Usage: uv run python scripts/reference_scores.py [--n 500] [--out DIR]
"""

import argparse
import json
import os
import time
from pathlib import Path

from clawgrab.scores import reference_scores


def main():
    """Parse the arguments, compute the scores, write the JSON and print it.

    Args:
        None.

    Returns:
        None.
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=500, help="test layouts")
    p.add_argument("--out", default=os.environ.get("RAYRUN_OUTPUT"), help="output folder, default $RAYRUN_OUTPUT")
    args = p.parse_args()
    if not args.out:
        raise SystemExit("give --out or set RAYRUN_OUTPUT")
    t0 = time.perf_counter()
    scores = reference_scores(args.n)
    scores["seconds"] = round(time.perf_counter() - t0, 1)
    text = json.dumps(scores, indent=2)
    print(text)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "reference_scores.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
