"""Configuration of PicoVLA-D."""

from __future__ import annotations

from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig

from .common import PicoVLAConfig


@PreTrainedConfig.register_subclass("picovla_d")
@dataclass
class PicoVLADConfig(PicoVLAConfig):
    """PicoVLA-D: one action per step, as the tokens dx, dz and grip.

    Args:
        n_bins: bins of the dx token and of the dz token.
        greedy: take the most likely action instead of sampling.
        temperature: sampling temperature when greedy is False.
        label_smoothing: share of the target probability spread over the bins of dx and dz in training. The grip
            is not smoothed.
    """

    n_bins: int = 21
    greedy: bool = True
    temperature: float = 1.0
    label_smoothing: float = 0.1
    chunk_size: int = 1  # one action per query; LeRobot's session code reads both names
    n_action_steps: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.chunk_size != 1 or self.n_action_steps != 1:
            raise ValueError("PicoVLA-D predicts one action per step: chunk_size and n_action_steps must be 1")
        if self.temperature <= 0:
            raise ValueError(
                f"temperature must be above 0, got {self.temperature}; use greedy for the likeliest action"
            )

    @property
    def action_delta_indices(self) -> None:
        """Only the current action is learned."""
        return None
