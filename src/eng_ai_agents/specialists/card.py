"""The card of a specialist: what it can do, how well, and how it was made."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Card:
    """Facts about one version of a specialist.

    Args:
        name: name of the specialist.
        version: name of this version.
        parent: the version it was trained from, or None.
        embodiment: the robot body.
        camera: what the specialist sees.
        action_format: what it outputs.
        vocabulary: words it knows.
        abilities: a choice of "act", "think" and "call_tools".
        context_fields: fields of Context it was trained with, besides the task.
        working_range: measured delivery rates, {change: {"rate": share, "episodes": count}}.
        recipe: name and arguments of the training recipe.
        cost: {"sim_steps": steps in the simulator, "gradient_steps": cloning updates}.
    """

    name: str
    version: str = "0"
    parent: str | None = None
    embodiment: str = ""
    camera: str = ""
    action_format: str = ""
    vocabulary: list[str] = field(default_factory=list)
    abilities: list[str] = field(default_factory=lambda: ["act"])
    context_fields: list[str] = field(default_factory=list)
    working_range: dict[str, dict[str, Any]] = field(default_factory=dict)
    recipe: dict[str, Any] = field(default_factory=dict)
    cost: dict[str, int] = field(default_factory=lambda: {"sim_steps": 0, "gradient_steps": 0})

    def to_json(self) -> str:
        """The card as JSON text."""
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> Card:
        """The card stored in JSON text."""
        return cls(**json.loads(text))
