"""Train a PicoVLA policy for ClawGrab v6 and write it as a LeRobot checkpoint.

Usage:
    python -m lerobot_policy_picovla.train clone OUT --policy picovla_d --seed 0 [--set use_film=false]
    python -m lerobot_policy_picovla.train ppo OUT --start CHECKPOINT --seed 0 [--set max_steps=819200]
    python -m lerobot_policy_picovla.train grpo OUT --start CHECKPOINT --seed 0 [--set group=16]

--set changes a field of the policy's configuration (clone) or of the settings of the algorithm (ppo and
grpo). OUT also gets training.json with the settings, the measurements and the versions. Nothing is uploaded.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
from clawgrab import data
from lerobot.policies.factory import make_policy_config

from .cloning import clone, demonstrations
from .common import PicoVLAPolicy
from .convert import options, save
from .modeling_picovla_c import PicoVLACPolicy
from .modeling_picovla_d import PicoVLADPolicy
from .reinforcement import GRPOSettings, PPOSettings, grpo, ppo


POLICIES: dict[str, type[PicoVLAPolicy]] = {"picovla_c": PicoVLACPolicy, "picovla_d": PicoVLADPolicy}


def finish(policy: PicoVLAPolicy, out: Path, record: dict[str, Any]) -> None:
    """Write the checkpoint and training.json, where a measurement that does not exist (NaN) is null."""
    save(policy, out)
    device = policy.config.device
    record["device"] = torch.cuda.get_device_name() if torch.device(device).type == "cuda" else str(device)
    record["versions"] = {p: version(p) for p in ("lerobot_policy_picovla", "clawgrab", "lerobot", "torch")}
    record["history"] = [
        {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in row.items()}
        for row in record.get("history", [])
    ]
    (out / "training.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(f"wrote {out}")


def main(argv: list[str] | None = None) -> None:
    """Run the command line."""
    p = argparse.ArgumentParser(description="Train a PicoVLA policy for ClawGrab v6.")
    p.add_argument("method", choices=("clone", "ppo", "grpo"))
    p.add_argument("out", type=Path, help="folder of the checkpoint")
    p.add_argument("--seed", type=int, required=True, help="training seed, from 0")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="a setting, as JSON")
    p.add_argument("--policy", choices=tuple(POLICIES), help="clone: the policy type")
    p.add_argument("--updates", type=int, default=8000, help="clone: gradient steps")
    p.add_argument("--batch", type=int, default=512, help="clone: samples per gradient step")
    p.add_argument("--subset", choices=data.SUBSETS, default="expert", help="clone: the demonstrations")
    p.add_argument("--revision", default="v6", help="clone: Hub revision of the dataset")
    p.add_argument("--root", type=Path, default=None, help="clone: a local copy of the dataset instead of the Hub")
    p.add_argument("--start", default=None, help="ppo, grpo: the picovla_d checkpoint to improve")
    p.add_argument("--start-revision", default=None, help="ppo, grpo: its Hub revision")
    args = p.parse_args(argv)
    settings = options(args.set)
    record: dict[str, Any] = {"method": args.method, "seed": args.seed}

    if args.method == "clone":
        if args.policy is None:
            p.error("clone needs --policy")
        torch.manual_seed(args.seed)
        policy = POLICIES[args.policy](make_policy_config(args.policy, push_to_hub=False, **settings))
        policy.to(policy.config.device)
        steps = demonstrations(args.subset, args.revision, args.root, policy.config.device)
        measured = clone(policy, steps, args.updates, args.batch, args.seed)
        source = str(args.root) if args.root else f"aegean-ai/clawgrab@{args.revision}"
        record |= {"dataset": source, "subset": args.subset, "updates": args.updates, "batch": args.batch}
        finish(policy, args.out, {**record, "settings": settings, **measured})
        return

    if args.start is None:
        p.error(f"{args.method} needs --start")
    policy = PicoVLADPolicy.from_pretrained(args.start, revision=args.start_revision)
    record |= {"start": args.start, "start_revision": args.start_revision}
    if args.method == "ppo":
        chosen: PPOSettings | GRPOSettings = PPOSettings(**settings)
        history = ppo(policy, chosen, args.seed)
    else:
        chosen = GRPOSettings(**settings)
        history = grpo(policy, chosen, args.seed)
    finish(policy, args.out, {**record, "settings": asdict(chosen), "history": history})


if __name__ == "__main__":
    main()
