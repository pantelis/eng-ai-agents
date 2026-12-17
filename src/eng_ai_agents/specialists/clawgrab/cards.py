"""Facts that hold for every PicoVLA specialist of the claw machine."""

from __future__ import annotations

from ..card import Card
from .machine import IMG, VOCAB


def pico_card(name: str) -> Card:
    """A new card for the specialist called name."""
    return Card(
        name=name,
        embodiment="claw machine, a claw that moves in a plane",
        camera=f"one front camera, {IMG} x {IMG} pixels",
        action_format="dx, dz in [-0.05, 0.05] per step, and a grip that is open or closed",
        vocabulary=VOCAB[1:],
    )
