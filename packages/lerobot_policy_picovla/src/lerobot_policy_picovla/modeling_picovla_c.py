"""PicoVLA-C as a LeRobot policy."""

from __future__ import annotations

from collections import deque
from typing import Any

import torch
from lerobot.utils.constants import ACTION

from .common import PicoVLAPolicy
from .configuration_picovla_c import PicoVLACConfig
from .networks import PicoVLAC


class PicoVLACPolicy(PicoVLAPolicy):
    """Draws a chunk of actions, executes the first n_action_steps of them, and draws again."""

    config_class = PicoVLACConfig
    name = "picovla_c"

    def __init__(self, config: PicoVLACConfig, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.model = PicoVLAC(
            d=config.d,
            layers=config.layers,
            heads=config.heads,
            use_film=config.use_film,
            words=len(config.vocabulary),
            text_length=config.text_length,
            image_size=config.image_size,
            d_act=config.d_act,
            act_layers=config.act_layers,
            act_heads=config.act_heads,
            horizon=config.chunk_size,
        )
        self.reset()

    def reset(self) -> None:
        """Forget the actions of the current chunk."""
        self._action_queue: deque[torch.Tensor] = deque(maxlen=self.config.n_action_steps)

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Any],
        noise: torch.Tensor | None = None,
        **kwargs: Any,  # noqa: ARG002
    ) -> torch.Tensor:
        """A chunk of claw actions.

        Args:
            batch: observation.image and task.
            noise: (B, chunk_size, 3) start of the flow; by default drawn from the global generator on the CPU, so
                that a seed gives the same noise on every device.

        Returns:
            (B, chunk_size, 3) actions: moves within max_step, and the grip as 1 (closed) or 0 (open).
        """
        img, text = self.inputs(batch)
        if noise is None:
            noise = torch.randn(len(img), self.config.chunk_size, 3)
        x = self.model.sample(img, text, self.config.flow_steps, noise.to(img.device))
        m = self.config.max_step
        return torch.cat([(x[..., :2] * m).clamp(-m, m), (x[..., 2:] > 0).float()], -1)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Any], **kwargs: Any) -> torch.Tensor:
        """The next action (B, 3), from a new chunk when the current one is used up."""
        if not self._action_queue:
            chunk = self.predict_action_chunk(batch, **kwargs)[:, : self.config.n_action_steps]
            self._action_queue.extend(chunk.transpose(0, 1))
        return self._action_queue.popleft()

    def forward(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        """Flow-matching loss of the demonstrated chunk.

        Args:
            batch: observation.image, task, action (B, chunk_size, 3), and action_is_pad (B, chunk_size), True past
                the end of the episode. There LeRobot repeats the last action; the moves become zero and the grip stays.

        Returns:
            the loss, and no extra values.
        """
        action = batch[ACTION]
        moves = action[..., :2] / self.config.max_step
        if "action_is_pad" in batch:
            moves = moves.masked_fill(batch["action_is_pad"][..., None], 0.0)
        chunk = torch.cat([moves, 2 * action[..., 2:] - 1], -1)
        return self.model.loss(*self.inputs(batch), chunk), {}
