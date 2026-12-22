"""Configuration of PicoVLA-C."""

from __future__ import annotations

from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig

from .common import PicoVLAConfig


@PreTrainedConfig.register_subclass("picovla_c")
@dataclass
class PicoVLACConfig(PicoVLAConfig):
    """PicoVLA-C: chunks of continuous actions, drawn by flow matching.

    Args:
        d_act: width of the action tokens.
        act_layers: decoder layers.
        act_heads: decoder attention heads.
        chunk_size: actions per chunk.
        n_action_steps: actions executed from each chunk before the next query, from 1 to chunk_size.
        flow_steps: Euler steps per chunk.
    """

    d_act: int = 64
    act_layers: int = 3
    act_heads: int = 4
    chunk_size: int = 8
    n_action_steps: int = 4
    flow_steps: int = 10

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError(f"n_action_steps must be from 1 to {self.chunk_size}, got {self.n_action_steps}")

    @property
    def action_delta_indices(self) -> list[int]:
        """The actions of the chunk that starts at the current step."""
        return list(range(self.chunk_size))
