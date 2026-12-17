"""The common shape of every specialist, and how it is saved and loaded."""

from __future__ import annotations

import importlib
import json
import pathlib
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .card import Card
from .context import Context


# kind stored in a saved folder -> module and class. A saved folder can only name one of these.
KINDS = {
    "picovla-d": ("eng_ai_agents.specialists.clawgrab.pico_d", "PicoD"),
    "picovla-c": ("eng_ai_agents.specialists.clawgrab.pico_c", "PicoC"),
}


class Specialist(ABC):
    """An agent for one narrow domain, which acts on a batch of environments.

    Args:
        model: the network. Its attribute config holds the arguments that rebuild it.
        card: what the specialist can do.
        options: settings of the acting loop that are stored with it, such as greedy.
    """

    kind: str
    model_class: type[torch.nn.Module]

    def __init__(self, model: torch.nn.Module, card: Card, options: dict[str, Any]) -> None:
        self.model, self.card, self.options = model.eval(), card, options
        self.start()

    @property
    def device(self) -> torch.device:
        """The device of the network."""
        return next(self.model.parameters()).device

    def start(self, seed: int = 0) -> None:
        """Forget the previous episodes and start the random numbers again from seed."""
        self.generator = torch.Generator().manual_seed(seed)

    def act(self, observation: np.ndarray, context: Context, alive: np.ndarray) -> np.ndarray:
        """Actions for one step.

        Args:
            observation: (n, 3, height, width) uint8 images.
            context: the task and the optional fields.
            alive: (n,) bool, the environments whose episode is still running.

        Returns:
            (n, action size) float32 actions, zero where alive is False.
        """
        context.check(self.card.context_fields)
        a = self._act(observation, context, np.asarray(alive, bool)).astype(np.float32)
        a[~np.asarray(alive, bool)] = 0
        return a

    @abstractmethod
    def _act(self, observation: np.ndarray, context: Context, alive: np.ndarray) -> np.ndarray:
        """Actions of act(), before the finished environments are set to zero."""

    def _tensors(self, observation: np.ndarray, context: Context) -> tuple[torch.Tensor, torch.Tensor]:
        """The images as floats in [0, 1] and the task as word ids, on the device of the network."""
        img = torch.as_tensor(observation, device=self.device).float() / 255
        return img, torch.as_tensor(context.task, device=self.device)


def save(specialist: Specialist, folder: str | pathlib.Path) -> None:
    """Write a specialist to a folder: weights, configuration and card.

    Args:
        specialist: the specialist to save.
        folder: the folder, created if needed.
    """
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().cpu().contiguous() for k, v in specialist.model.state_dict().items()}
    save_file(weights, folder / "model.safetensors")
    config = {"kind": specialist.kind, "model": specialist.model.config, "options": specialist.options}
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    (folder / "card.json").write_text(specialist.card.to_json())


def load(folder: str | pathlib.Path, device: str | None = None) -> Specialist:
    """Read a specialist that save() wrote.

    Args:
        folder: the folder.
        device: where the network runs; by default the GPU when there is one.

    Returns:
        the specialist.
    """
    folder = pathlib.Path(folder)
    config = json.loads((folder / "config.json").read_text())
    if config.get("kind") not in KINDS:
        raise ValueError(f"{folder} holds an unknown kind of specialist: {config.get('kind')}")
    module, name = KINDS[config["kind"]]
    cls = getattr(importlib.import_module(module), name)
    model = cls.model_class(**config["model"])
    model.load_state_dict(load_file(folder / "model.safetensors"))
    card = Card.from_json((folder / "card.json").read_text())
    return cls(model.to(device or ("cuda" if torch.cuda.is_available() else "cpu")), card=card, **config["options"])
