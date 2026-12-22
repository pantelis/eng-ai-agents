"""PicoVLA-D as a LeRobot policy."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from lerobot.utils.constants import ACTION

from .common import PicoVLAPolicy
from .configuration_picovla_d import PicoVLADConfig
from .networks import PicoVLAD


CLOSED = 0.5  # a grip command above this closes the claw


class PicoVLADPolicy(PicoVLAPolicy):
    """Predicts the tokens dx, dz and grip at every step and returns the action at the centers of the bins."""

    config_class = PicoVLADConfig
    name = "picovla_d"

    def __init__(self, config: PicoVLADConfig, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.model = PicoVLAD(
            d=config.d,
            layers=config.layers,
            heads=config.heads,
            use_film=config.use_film,
            words=len(config.vocabulary),
            text_length=config.text_length,
            image_size=config.image_size,
            token_sizes=[config.n_bins, config.n_bins, 2],
        )
        width = 2 * config.max_step / (config.n_bins - 1)
        centers = torch.tensor([-config.max_step + i * width for i in range(config.n_bins)], dtype=torch.float32)
        self.register_buffer("centers", centers, persistent=False)

    def reset(self) -> None:
        """Nothing to forget: every action depends only on the current observation."""

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Any], **kwargs: Any) -> torch.Tensor:  # noqa: ARG002
        """The next action as a chunk of one, (B, 1, 3)."""
        h = self.model.context(*self.inputs(batch))
        z = self.model.act(h, self.config.greedy, self.config.temperature)
        return self.actions(z)[:, None]

    @torch.no_grad()
    def select_action(self, batch: dict[str, Any], **kwargs: Any) -> torch.Tensor:
        """The next action (B, 3): dx, dz and grip."""
        return self.predict_action_chunk(batch, **kwargs)[:, 0]

    def actions(self, z: torch.Tensor) -> torch.Tensor:
        """Claw actions (B, 3) at the centers of the bins of the tokens z (B, 3)."""
        return torch.cat([self.centers[z[:, :2]], z[:, 2:].float()], 1)

    def to_tokens(self, action: torch.Tensor) -> torch.Tensor:
        """Tokens (B, 3) of claw actions (B, 3)."""
        m = self.config.max_step
        bins = ((action[:, :2].clamp(-m, m) + m) / (2 * m) * (self.config.n_bins - 1)).round().long()
        return torch.cat([bins, (action[:, 2:] > CLOSED).long()], 1)

    def forward(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        """Cross-entropy of the demonstrated action tokens.

        Args:
            batch: observation.image, task, and action (B, 3).

        Returns:
            the loss, and no extra values.
        """
        z = self.to_tokens(batch[ACTION])
        dx, dz, grip = self.model.logits(self.model.context(*self.inputs(batch)), z)
        smoothing = self.config.label_smoothing
        loss = (
            F.cross_entropy(dx, z[:, 0], label_smoothing=smoothing)
            + F.cross_entropy(dz, z[:, 1], label_smoothing=smoothing)
            + F.cross_entropy(grip, z[:, 2])
        )
        return loss, {}
