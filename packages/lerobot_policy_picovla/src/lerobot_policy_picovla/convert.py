"""Turn a checkpoint of the book pages into a LeRobot checkpoint.

Usage: python -m lerobot_policy_picovla.convert SOURCE OUT [--revision REV] [--set name=value ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from lerobot.policies.factory import make_pre_post_processors
from safetensors.torch import load_file

from .common import PicoVLAPolicy
from .configuration_picovla_c import PicoVLACConfig
from .configuration_picovla_d import PicoVLADConfig
from .modeling_picovla_c import PicoVLACPolicy
from .modeling_picovla_d import PicoVLADPolicy


D_KEYS = {"d", "layers", "heads", "use_film", "n_bins"}
C_KEYS = {"d", "layers", "heads", "use_film", "d_act", "act_layers", "act_heads", "horizon"}


def options(items: list[str]) -> dict[str, Any]:
    """The settings of command-line items NAME=VALUE, with each value read as JSON."""
    out = {}
    for item in items:
        name, _, value = item.partition("=")
        out[name] = json.loads(value)
    return out


def save(policy: PicoVLAPolicy, out: str | Path) -> None:
    """Write a policy with its processors, which LeRobot needs to load it."""
    policy.save_pretrained(out)
    for processor in make_pre_post_processors(policy.config):
        processor.save_pretrained(out)


def convert(source: str | Path, out: str | Path, revision: str | None = None, **settings: Any) -> PicoVLAPolicy:
    """Write a LeRobot checkpoint with the weights of a book checkpoint.

    Args:
        source: a Hub repository or a local folder with config.json and model.safetensors.
        out: the folder to write.
        revision: Hub revision of source.
        settings: further fields of the configuration, such as n_action_steps or greedy.

    Returns:
        the policy, on the device that LeRobot picked.
    """

    def file(name: str) -> Path:
        if Path(source).is_dir():
            return Path(source) / name
        return Path(hf_hub_download(str(source), name, revision=revision))

    sizes = json.loads(file("config.json").read_text())
    is_c = "horizon" in sizes
    unknown = set(sizes) - (C_KEYS if is_c else D_KEYS)
    if unknown:
        raise ValueError(f"{source} has settings that the policy does not know: {sorted(unknown)}")
    if is_c:
        sizes["chunk_size"] = sizes.pop("horizon")
        policy: PicoVLAPolicy = PicoVLACPolicy(PicoVLACConfig(**{**sizes, "push_to_hub": False, **settings}))
    else:
        policy = PicoVLADPolicy(PicoVLADConfig(**{**sizes, "push_to_hub": False, **settings}))
    policy.model.load_state_dict(load_file(file("model.safetensors")))
    policy.to(policy.config.device).eval()
    save(policy, out)
    return policy


def main(argv: list[str] | None = None) -> None:
    """Run the command line."""
    p = argparse.ArgumentParser(description="Turn a checkpoint of the book pages into a LeRobot checkpoint.")
    p.add_argument("source", help="Hub repository or local folder")
    p.add_argument("out", type=Path, help="folder to write")
    p.add_argument("--revision", default=None, help="Hub revision of the source")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="a field of the configuration")
    args = p.parse_args(argv)
    convert(args.source, args.out, args.revision, **options(args.set))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
