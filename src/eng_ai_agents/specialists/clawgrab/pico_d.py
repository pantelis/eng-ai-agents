"""PicoVLA-D: a small VLA that predicts discrete action tokens, and the specialist around it."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from ..base import Specialist
from ..card import Card
from ..context import Context
from .backbone import Backbone
from .cards import pico_card
from .expert import TOKEN_SIZES, from_tokens


class PicoVLAD(Backbone):
    """A small vision-language-action policy with an autoregressive action-token head.

    The summary token h gives the distribution of the dx token, then of the dz token given dx, then of the
    grip token given both.

    Args:
        d: width of the tokens.
        layers: transformer layers.
        heads: attention heads.
        use_film: condition the convolutions on the instruction.
        fields: fields of Context that the network reads besides the task; only "mistake" is available.
    """

    def __init__(
        self, d: int = 128, layers: int = 3, heads: int = 4, use_film: bool = True, fields: Sequence[str] = ()
    ) -> None:
        super().__init__(d, layers, heads, use_film)
        if set(fields) - {"mistake"}:
            raise ValueError(f"PicoVLA-D can read only the field mistake, got {list(fields)}")
        self.config = {"d": d, "layers": layers, "heads": heads, "use_film": use_film, "fields": list(fields)}
        self.temp = 1.0  # sampling temperature: the policy is softmax(logits / temp)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, k)) for k in TOKEN_SIZES])
        self.tok = nn.ModuleList([nn.Embedding(k, d) for k in TOKEN_SIZES[:-1]])
        self.value = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))  # critic, used by PPO
        if fields:
            self.label = nn.Embedding(3, d)  # mistake: 0 unknown, 1 False, 2 True
            nn.init.zeros_(self.label.weight)  # a new label changes nothing until it is trained

    def context(self, img: torch.Tensor, text: torch.Tensor, mistake: torch.Tensor | None = None) -> torch.Tensor:
        """Summary vector h of an observation.

        Args:
            img: (B, 3, IMG, IMG) images in [0, 1].
            text: (B, L_TEXT) word ids.
            mistake: (B,) labels, 0 unknown, 1 False, 2 True; None means unknown.

        Returns:
            (B, d) vectors.
        """
        extra = None
        if self.config["fields"]:
            extra = self.label(
                torch.zeros(len(img), dtype=torch.long, device=img.device) if mistake is None else mistake
            )
        return self.tokens(img, text, extra)[0][:, 0]

    def log_prob(self, h: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """log pi(z | o, l), the sum over the three tokens of log p(z_j | h, z_<j).

        Args:
            h: (B, d) summary vectors.
            z: (B, 3) action tokens.

        Returns:
            the log-probability (B,) and the logits of the three tokens.
        """
        lp, logits, c = torch.zeros(len(h), device=h.device), [], h
        for j, head in enumerate(self.heads):
            scores = head(c) / self.temp
            logits.append(scores)
            lp = lp + F.log_softmax(scores, -1).gather(1, z[:, j : j + 1]).squeeze(1)
            if j < len(self.tok):
                c = c + self.tok[j](z[:, j])
        return lp, logits

    @torch.no_grad()
    def act(self, h: torch.Tensor, greedy: bool = True, generator: torch.Generator | None = None) -> torch.Tensor:
        """Action tokens (B, 3) for summary vectors h (B, d).

        Args:
            h: summary vectors from context().
            greedy: take the most likely tokens instead of sampling.
            generator: CPU generator of the samples.

        Returns:
            the tokens.
        """
        c, z = h, []
        for j, head in enumerate(self.heads):
            scores = head(c) / self.temp
            if greedy:
                zj = scores.argmax(-1)
            else:
                zj = torch.multinomial(scores.softmax(-1).cpu(), 1, generator=generator).squeeze(1).to(h.device)
            z.append(zj)
            if j < len(self.tok):
                c = c + self.tok[j](zj)
        return torch.stack(z, 1)


class PicoD(Specialist):
    """The specialist built on PicoVLA-D. It predicts one action per step.

    Args:
        model: the network.
        card: what it can do; by default the facts that hold for every PicoVLA-D.
        greedy: take the most likely action instead of sampling.
    """

    kind, model_class = "picovla-d", PicoVLAD

    def __init__(self, model: PicoVLAD, card: Card | None = None, greedy: bool = True) -> None:
        card = card or pico_card(self.kind)
        card.context_fields = list(model.config["fields"])
        super().__init__(model, card, {"greedy": greedy})

    @torch.no_grad()
    def _act(self, observation: np.ndarray, context: Context, alive: np.ndarray) -> np.ndarray:  # noqa: ARG002
        """Actions at the centers of the predicted bins."""
        img, text = self._tensors(observation, context)
        label = {None: 0, False: 1, True: 2}[context.mistake]
        h = self.model.context(img, text, torch.full((len(img),), label, device=img.device))
        return from_tokens(self.model.act(h, self.options["greedy"], self.generator).cpu().numpy())
