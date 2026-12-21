"""Record the three published ClawGrab v6 subsets and the evaluation sets.

The dataset goes to $RAYRUN_OUTPUT/clawgrab (or --out), one subfolder per subset:

- expert-all: train episodes 0..1999 of the expert, every outcome.
- expert: the delivered episodes of expert-all, from the same recording pass.
- noisy-expert: train episodes 2000..2999 at noise rate 0.02 and 3000..3999 at rate 0.05.

It also writes eval/validation.parquet (200 layouts) and eval/test.parquet (500 layouts), and
prints the counts. With --smoke it records 20 episodes per subset instead.

Usage: uv run python scripts/record_v6.py [--smoke] [--out DIR] [--batch-size N]
"""

import argparse
import json
import os
import time
from pathlib import Path

import pyarrow.parquet as pq

from clawgrab.evalsets import SIZES, write_eval_set
from clawgrab.layout import sample_episode
from clawgrab.record import record_subsets

NOISE = ((2000, 0.02), (3000, 0.05))   # (first train index, rate) of each noisy-expert block


def counts(folder):
    """Episode and frame counts of a written subset.

    Args:
        folder: dataset folder of the subset.

    Returns:
        dict with episodes, frames and the number of each end reason.
    """
    rows = pq.read_table(folder / "meta" / "clawgrab_episodes.parquet").to_pylist()
    out = {"episodes": len(rows), "frames": sum(r["length"] for r in rows)}
    for reason in ("delivered", "wrong_square", "time_limit"):
        out[reason] = sum(r["end_reason"] == reason for r in rows)
    return out


def main():
    """Parse the arguments, record the subsets, write the evaluation sets and print the counts.

    Args:
        None.

    Returns:
        None.
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--smoke", action="store_true", help="20 episodes per subset")
    p.add_argument("--out", default=os.environ.get("RAYRUN_OUTPUT"), help="output folder, default $RAYRUN_OUTPUT")
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--only", choices=("expert", "noisy-expert", "eval"), action="append",
                   help="record only these parts (repeatable); default all")
    args = p.parse_args()
    if not args.out:
        raise SystemExit("give --out or set RAYRUN_OUTPUT")
    parts = set(args.only or ("expert", "noisy-expert", "eval"))
    repo = Path(args.out) / "clawgrab"
    n_expert, n_noisy = (20, 10) if args.smoke else (2000, 1000)
    summary = {"smoke": args.smoke, "batch_size": args.batch_size}
    t0 = time.perf_counter()
    if "expert" in parts:
        specs = [sample_episode("train", i) for i in range(n_expert)]
        start = time.perf_counter()
        record_subsets(specs, "expert", 0.0, [(repo, "all"), (repo, "delivered")], batch_size=args.batch_size,
                       subfolders=["expert-all", "expert"])
        summary["expert_seconds"] = time.perf_counter() - start
        summary["expert_episodes_per_second"] = n_expert / summary["expert_seconds"]
    if "noisy-expert" in parts:
        specs, rates = [], []
        for first, rate in NOISE:
            specs += [sample_episode("train", first + i) for i in range(n_noisy)]
            rates += [rate] * n_noisy
        start = time.perf_counter()
        record_subsets(specs, "noisy-expert", rates, [(repo, "all")], batch_size=args.batch_size,
                       subfolders=["noisy-expert"])
        summary["noisy_seconds"] = time.perf_counter() - start
        summary["noisy_episodes_per_second"] = len(specs) / summary["noisy_seconds"]
    if "eval" in parts:
        (repo / "eval").mkdir(parents=True, exist_ok=True)
        for split, n in SIZES.items():
            write_eval_set(split, n, repo / "eval" / f"{split}.parquet")
            summary[f"eval_{split}_layouts"] = pq.read_metadata(repo / "eval" / f"{split}.parquet").num_rows
    for sub in ("expert-all", "expert", "noisy-expert"):
        if (repo / sub / "meta" / "clawgrab_episodes.parquet").exists():
            summary[sub] = counts(repo / sub)
    if "noisy-expert" in summary:
        rows = pq.read_table(repo / "noisy-expert" / "meta" / "clawgrab_episodes.parquet").to_pylist()
        summary["noisy-expert"]["rates"] = [rate for _, rate in NOISE]
        summary["noisy-expert"]["per_rate"] = n_noisy
        summary["noisy-expert"]["delivered_per_rate"] = {
            str(rate): sum(r["end_reason"] == "delivered" for r in rows if r["noise_rate"] == rate) for _, rate in NOISE}
    summary["total_seconds"] = time.perf_counter() - t0
    text = json.dumps(summary, indent=2)
    print(text)
    (Path(args.out) / f"record_v6_summary{'_' + '_'.join(sorted(parts)) if args.only else ''}.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
