"""The part that PicoVLA-D and PicoVLA-C share: an image and an instruction become tokens."""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from .machine import IMG, L_TEXT, VOCAB


class Backbone(nn.Module):
    """Convolutions modulated by the instruction, then a transformer.

    The image passes through three stride-2 convolutions, each modulated by the instruction (FiLM), which
    leaves an 8 x 8 grid of patch features. The transformer reads a summary token, the 64 patch tokens and
    the instruction tokens.

    Args:
        d: width of the tokens.
        layers: transformer layers.
        heads: attention heads.
        use_film: condition the convolutions on the instruction.
    """

    def __init__(self, d: int, layers: int, heads: int, use_film: bool) -> None:
        super().__init__()
        self.use_film = use_film
        self.convs = nn.ModuleList([nn.Conv2d(5, 32, 4, 2, 1), nn.Conv2d(32, 64, 4, 2, 1), nn.Conv2d(64, d, 4, 2, 1)])
        self.norms = nn.ModuleList([nn.GroupNorm(8, c.out_channels) for c in self.convs])
        self.film = nn.ModuleList([nn.Linear(d, 2 * c.out_channels) for c in self.convs])
        ys, xs = torch.meshgrid(torch.linspace(1, 0, IMG), torch.linspace(0, 1, IMG), indexing="ij")
        self.register_buffer("coords", torch.stack([xs, ys])[None])  # x and z of every pixel, as two channels
        self.word = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.img_pos = nn.Parameter(0.02 * torch.randn(1, 64, d))
        self.txt_pos = nn.Parameter(0.02 * torch.randn(1, L_TEXT, d))
        self.cls = nn.Parameter(0.02 * torch.randn(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def tokens(
        self, img: torch.Tensor, text: torch.Tensor, extra: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokens of an observation.

        Args:
            img: (B, 3, IMG, IMG) images in [0, 1].
            text: (B, L_TEXT) word ids, 0 for padding.
            extra: (B, d) vector added to the mean word embedding and to the summary token, or None.

        Returns:
            the normalized tokens (B, 65 + L_TEXT, d), which are the summary token, the patch tokens and the word
            tokens, and the padding mask of the same length, True where the token is a padded word.
        """
        w = self.word(text)
        keep = (text != 0).unsqueeze(-1).float()
        u = (w * keep).sum(1) / keep.sum(1)  # mean word embedding
        summary = self.cls.expand(len(img), -1, -1)
        if extra is not None:
            u, summary = u + extra, summary + extra[:, None]
        x = torch.cat([img, self.coords.expand(len(img), -1, -1, -1)], 1)
        for conv, norm, film in zip(self.convs, self.norms, self.film, strict=True):
            x = norm(conv(x))
            if self.use_film:
                gamma, beta = film(u).chunk(2, -1)
                x = x * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
            x = F.gelu(x)
        patches = x.flatten(2).transpose(1, 2) + self.img_pos
        tokens = torch.cat([summary, patches, w + self.txt_pos], 1)
        pad = torch.cat([torch.zeros(len(img), 65, dtype=torch.bool, device=img.device), text == 0], 1)
        return self.norm(self.encoder(tokens, src_key_padding_mask=pad)), pad
