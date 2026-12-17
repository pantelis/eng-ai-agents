"""PicoVLA-C: a small VLA that draws chunks of continuous actions, and the specialist around it."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from ..base import Specialist
from ..card import Card
from ..context import Context
from .backbone import Backbone
from .cards import pico_card
from .machine import MAX_STEP


FLOW_STEPS = 10  # Euler steps per chunk


class PicoVLAC(Backbone):
    """A small vision-language-action policy with a flow-matching action expert.

    The expert is a transformer decoder over the actions of a chunk. It reads the backbone tokens by
    cross-attention and predicts the velocity of the straight path from noise x_0 to the chunk x_1.

    Args:
        d: width of the backbone tokens.
        layers: backbone transformer layers.
        heads: backbone attention heads.
        d_act: width of the action tokens.
        act_layers: expert decoder layers.
        act_heads: expert attention heads.
        horizon: actions per chunk, H.
        use_film: condition the convolutions on the instruction.
    """

    def __init__(
        self,
        *,
        d: int = 128,
        layers: int = 3,
        heads: int = 4,
        d_act: int = 64,
        act_layers: int = 3,
        act_heads: int = 4,
        horizon: int = 8,
        use_film: bool = True,
    ) -> None:
        super().__init__(d, layers, heads, use_film)
        self.config = {
            "d": d,
            "layers": layers,
            "heads": heads,
            "d_act": d_act,
            "act_layers": act_layers,
            "act_heads": act_heads,
            "horizon": horizon,
            "use_film": use_film,
        }
        self.horizon, self.d_act = horizon, d_act
        self.mem_proj = nn.Linear(d, d_act)  # backbone tokens, width d to d_act
        self.act_in = nn.Linear(3, d_act)  # one action (or noisy action) to a token
        self.act_pos = nn.Parameter(0.02 * torch.randn(1, horizon, d_act))
        self.time_mlp = nn.Sequential(nn.Linear(d_act, d_act), nn.GELU(), nn.Linear(d_act, d_act))
        dec = nn.TransformerDecoderLayer(d_act, act_heads, 4 * d_act, dropout=0.0, batch_first=True, norm_first=True)
        self.expert = nn.TransformerDecoder(dec, act_layers)
        self.act_norm = nn.LayerNorm(d_act)
        self.act_out = nn.Linear(d_act, 3)

    def time_embedding(self, tau: torch.Tensor) -> torch.Tensor:
        """Embedding of the flow time: sinusoids of tau, then a two-layer MLP.

        Args:
            tau: (B,) flow times in [0, 1].

        Returns:
            (B, d_act) embedding.
        """
        freqs = torch.exp(torch.linspace(0, math.log(1000.0), self.d_act // 2, device=tau.device))
        angle = tau[:, None] * freqs[None]
        return self.time_mlp(torch.cat([angle.sin(), angle.cos()], -1))

    def velocity(self, x: torch.Tensor, tau: torch.Tensor, mem: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        """Velocity of the flow at the noisy chunk x and time tau.

        Args:
            x: (B, horizon, 3) noisy chunk x_tau.
            tau: (B,) flow times in [0, 1].
            mem: (B, 70, d) backbone tokens from tokens().
            pad: (B, 70) padding mask from tokens(); padded tokens are not read.

        Returns:
            (B, horizon, 3) predicted velocity.
        """
        a = self.act_in(x) + self.act_pos + self.time_embedding(tau)[:, None]
        h = self.expert(a, self.mem_proj(mem), memory_key_padding_mask=pad)
        return self.act_out(self.act_norm(h))

    def loss(self, img: torch.Tensor, text: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:
        """Flow-matching loss: the mean squared error of the velocity on the straight path.

        Draws x_0 from N(0, I) and tau from U(0, 1), forms x_tau = (1 - tau) x_0 + tau x_1,
        and regresses the velocity onto x_1 - x_0.

        Args:
            img: (B, 3, IMG, IMG) images.
            text: (B, L_TEXT) instruction word ids.
            chunk: (B, horizon, 3) scripted expert chunks x_1 in [-1, 1].

        Returns:
            the scalar loss.
        """
        mem, pad = self.tokens(img, text)
        x0 = torch.randn_like(chunk)
        tau = torch.rand(len(chunk), device=chunk.device)
        xt = (1 - tau[:, None, None]) * x0 + tau[:, None, None] * chunk
        return F.mse_loss(self.velocity(xt, tau, mem, pad), chunk - x0)

    @torch.no_grad()
    def sample(
        self, img: torch.Tensor, text: torch.Tensor, steps: int = 10, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Draw a chunk by Euler integration of the velocity from tau = 0 (noise) to tau = 1.

        Args:
            img: (B, 3, IMG, IMG) images.
            text: (B, L_TEXT) instruction word ids.
            steps: Euler steps.
            generator: optional CPU torch.Generator that fixes the starting noise.

        Returns:
            (B, horizon, 3) chunks.
        """
        mem, pad = self.tokens(img, text)
        x = torch.randn(len(img), self.horizon, 3, generator=generator).to(img.device)
        for k in range(steps):
            tau = torch.full((len(img),), k / steps, device=img.device)
            x = x + self.velocity(x, tau, mem, pad) / steps
        return x


def actions_to_env(x: np.ndarray) -> np.ndarray:
    """Map actions of a chunk to actions of the machine.

    Args:
        x: (N, 3) actions in any range: dx and dz in units of MAX_STEP, and a grip above 0 means closed.

    Returns:
        (N, 3) float32 actions: clipped moves, and the grip as 1.0 (closed) or 0.0 (open).
    """
    moves = np.clip(x[:, :2] * MAX_STEP, -MAX_STEP, MAX_STEP)
    return np.concatenate([moves, x[:, 2:] > 0], 1).astype(np.float32)


class PicoC(Specialist):
    """The specialist built on PicoVLA-C. It draws a chunk, executes its first actions, and draws again.

    Every environment keeps a queue of the actions it has not executed yet. Environments whose queue is empty
    are queried together.

    Args:
        model: the network.
        card: what it can do; by default the facts that hold for every PicoVLA-C.
        execute: actions executed from each chunk before the next query, from 1 to the chunk length.
    """

    kind, model_class = "picovla-c", PicoVLAC

    def __init__(self, model: PicoVLAC, card: Card | None = None, execute: int = 1) -> None:
        if not 1 <= execute <= model.horizon:
            raise ValueError(f"execute must be from 1 to {model.horizon}, got {execute}")
        super().__init__(model, card or pico_card(self.kind), {"execute": execute})

    def start(self, seed: int = 0) -> None:
        """Forget the chunks of the previous episodes and start the noise again from seed."""
        super().start(seed)
        self.queue: np.ndarray | None = None  # (n, execute, 3) actions of the current chunks
        self.queries = 0  # chunks drawn since start, one per environment and query

    def _act(self, observation: np.ndarray, context: Context, alive: np.ndarray) -> np.ndarray:
        """The next action of every running environment, with new chunks where the queue is empty."""
        n, execute = len(alive), self.options["execute"]
        if self.queue is None or len(self.queue) != n:
            self.queue, self.left = np.zeros((n, execute, 3), np.float32), np.zeros(n, int)
        need = np.flatnonzero(alive & (self.left == 0))
        if len(need):
            part = Context(task=np.asarray(context.task)[need])
            img, text = self._tensors(observation[need], part)
            x = self.model.sample(img, text, FLOW_STEPS, self.generator)[:, :execute].cpu().numpy()
            self.queue[need] = actions_to_env(x.reshape(-1, 3)).reshape(len(need), execute, 3)
            self.left[need] = execute
            self.queries += len(need)
        a, live = np.zeros((n, 3), np.float32), np.flatnonzero(alive)
        a[live] = self.queue[live, execute - self.left[live]]
        self.left[live] -= 1
        return a
