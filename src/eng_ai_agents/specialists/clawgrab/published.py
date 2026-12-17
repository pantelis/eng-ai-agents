"""The specialists that the pages publish on the Hugging Face Hub."""

from __future__ import annotations

import json
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from ..base import Specialist
from .pico_c import PicoC, PicoVLAC
from .pico_d import PicoD, PicoVLAD


# delivery rates over 500 episodes of every test in run.CHANGES, seed 123, measured on 2026-12-16
MEASURED = {
    "picovla-d": {"usual": 0.660, "position": 0.020, "light": 0.544, "size": 0.272, "dynamics": 0.018},
    "picovla-c": {"usual": 0.526, "position": 0.086, "light": 0.312, "size": 0.386, "dynamics": 0.122},
}
PUBLISHED = {
    "picovla-d": ("aegean-ai/picovla-d-clawgrab-bc", "v2", PicoVLAD, PicoD, {}),
    "picovla-c": ("aegean-ai/picovla-c-clawgrab-bc", "v1", PicoVLAC, PicoC, {"execute": 4}),
}


def published(name: str, device: str | None = None, **options: Any) -> Specialist:
    """Download a published specialist.

    Args:
        name: "picovla-d" or "picovla-c".
        device: where the network runs; by default the GPU when there is one.
        options: settings of the acting loop, such as execute=4 for PicoVLA-C.

    Returns:
        the specialist, with the repository and the revision as the version on its card.
    """
    repo, revision, model_class, cls, defaults = PUBLISHED[name]
    with open(hf_hub_download(repo, "config.json", revision=revision)) as f:  # noqa: PTH123
        model = model_class(**json.load(f))
    model.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors", revision=revision)))
    specialist = cls(model.to(device or ("cuda" if torch.cuda.is_available() else "cpu")), **{**defaults, **options})
    specialist.card.version = f"{repo}@{revision}"
    specialist.card.recipe = {"name": "clone", "steps": 8000}
    specialist.card.working_range = {k: {"rate": v, "episodes": 500} for k, v in MEASURED[name].items()}
    return specialist
