"""The networks of PicoVLA-D and PicoVLA-C.

They repeat eng_ai_agents.specialists.clawgrab (backbone.py, pico_d.py, pico_c.py), so that a GPU job can
install the policies without the rest of the course package. The parameter names are the same, so the
same weights load in both, and the tests check that both give the same actions.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


N_PATCHES = 64  # the 8 x 8 grid that three stride-2 convolutions leave of a 64 x 64 image


class Backbone(nn.Module):
    """Convolutions modulated by the instruction (FiLM), then a transformer over image and word tokens.

    Args:
        d: width of the tokens.
        layers: transformer layers.
        heads: attention heads.
        use_film: condition the convolutions on the instruction.
        words: size of the vocabulary, with the padding.
        text_length: words per instruction.
        image_size: side of the image in pixels.
    """

    def __init__(
        self, *, d: int, layers: int, heads: int, use_film: bool, words: int, text_length: int, image_size: int
    ) -> None:
        super().__init__()
        self.use_film = use_film
        self.convs = nn.ModuleList([nn.Conv2d(5, 32, 4, 2, 1), nn.Conv2d(32, 64, 4, 2, 1), nn.Conv2d(64, d, 4, 2, 1)])
        self.norms = nn.ModuleList([nn.GroupNorm(8, c.out_channels) for c in self.convs])
        self.film = nn.ModuleList([nn.Linear(d, 2 * c.out_channels) for c in self.convs])
        ys, xs = torch.meshgrid(torch.linspace(1, 0, image_size), torch.linspace(0, 1, image_size), indexing="ij")
        self.register_buffer("coords", torch.stack([xs, ys])[None])  # x and z of every pixel, as two channels
        self.word = nn.Embedding(words, d, padding_idx=0)
        self.img_pos = nn.Parameter(0.02 * torch.randn(1, N_PATCHES, d))
        self.txt_pos = nn.Parameter(0.02 * torch.randn(1, text_length, d))
        self.cls = nn.Parameter(0.02 * torch.randn(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def tokens(self, img: torch.Tensor, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokens of an observation.

        Args:
            img: (B, 3, H, W) images in [0, 1].
            text: (B, L) word ids, 0 for padding.

        Returns:
            the normalized tokens (B, 1 + N_PATCHES + L, d): the summary token, the patches and the words; and the
            padding mask of the same length, True where the token is a padded word.
        """
        w = self.word(text)
        keep = (text != 0).unsqueeze(-1).float()
        u = (w * keep).sum(1) / keep.sum(1)  # mean word embedding
        x = torch.cat([img, self.coords.expand(len(img), -1, -1, -1)], 1)
        for conv, norm, film in zip(self.convs, self.norms, self.film, strict=True):
            x = norm(conv(x))
            if self.use_film:
                gamma, beta = film(u).chunk(2, -1)
                x = x * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
            x = F.gelu(x)
        patches = x.flatten(2).transpose(1, 2) + self.img_pos
        tokens = torch.cat([self.cls.expand(len(img), -1, -1), patches, w + self.txt_pos], 1)
        seen = torch.zeros(len(img), 1 + N_PATCHES, dtype=torch.bool, device=img.device)
        pad = torch.cat([seen, text == 0], 1)
        return self.norm(self.encoder(tokens, src_key_padding_mask=pad)), pad


class PicoVLAD(Backbone):
    """The backbone with an autoregressive head over the tokens dx, dz and grip.

    Args:
        d, layers, heads, use_film, words, text_length, image_size: see Backbone.
        token_sizes: values of each action token.
    """

    def __init__(self, *, d: int, token_sizes: list[int], **backbone: int) -> None:
        super().__init__(d=d, **backbone)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, k)) for k in token_sizes])
        self.tok = nn.ModuleList([nn.Embedding(k, d) for k in token_sizes[:-1]])
        self.value = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))  # critic, used by PPO

    def context(self, img: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """Summary vector (B, d) of an observation."""
        return self.tokens(img, text)[0][:, 0]

    def logits(self, h: torch.Tensor, z: torch.Tensor) -> list[torch.Tensor]:
        """Scores of the three tokens, each given the tokens z (B, 3) before it."""
        out, c = [], h
        for j, head in enumerate(self.heads):
            out.append(head(c))
            if j < len(self.tok):
                c = c + self.tok[j](z[:, j])
        return out

    def act(self, h: torch.Tensor, greedy: bool, temperature: float) -> torch.Tensor:
        """Action tokens (B, 3): the most likely ones, or samples of softmax(scores / temperature)."""
        c, z = h, []
        for j, head in enumerate(self.heads):
            scores = head(c)
            zj = scores.argmax(-1) if greedy else torch.multinomial((scores / temperature).softmax(-1), 1).squeeze(1)
            z.append(zj)
            if j < len(self.tok):
                c = c + self.tok[j](zj)
        return torch.stack(z, 1)


class PicoVLAC(Backbone):
    """The backbone with a flow-matching decoder that draws chunks of continuous actions.

    Args:
        d, layers, heads, use_film, words, text_length, image_size: see Backbone.
        d_act: width of the action tokens.
        act_layers: decoder layers.
        act_heads: decoder attention heads.
        horizon: actions per chunk.
    """

    def __init__(self, *, d: int, d_act: int, act_layers: int, act_heads: int, horizon: int, **backbone: int) -> None:
        super().__init__(d=d, **backbone)
        self.horizon, self.d_act = horizon, d_act
        self.mem_proj = nn.Linear(d, d_act)
        self.act_in = nn.Linear(3, d_act)
        self.act_pos = nn.Parameter(0.02 * torch.randn(1, horizon, d_act))
        self.time_mlp = nn.Sequential(nn.Linear(d_act, d_act), nn.GELU(), nn.Linear(d_act, d_act))
        dec = nn.TransformerDecoderLayer(d_act, act_heads, 4 * d_act, dropout=0.0, batch_first=True, norm_first=True)
        self.expert = nn.TransformerDecoder(dec, act_layers)
        self.act_norm = nn.LayerNorm(d_act)
        self.act_out = nn.Linear(d_act, 3)

    def velocity(self, x: torch.Tensor, tau: torch.Tensor, mem: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        """Velocity (B, horizon, 3) of the flow at the noisy chunk x and time tau (B,), given the backbone tokens."""
        freqs = torch.exp(torch.linspace(0, math.log(1000.0), self.d_act // 2, device=tau.device))
        angle = tau[:, None] * freqs[None]
        time = self.time_mlp(torch.cat([angle.sin(), angle.cos()], -1))
        a = self.act_in(x) + self.act_pos + time[:, None]
        return self.act_out(self.act_norm(self.expert(a, self.mem_proj(mem), memory_key_padding_mask=pad)))

    def loss(self, img: torch.Tensor, text: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:
        """Mean squared error of the velocity on the straight path from noise to chunk (B, horizon, 3) in [-1, 1]."""
        mem, pad = self.tokens(img, text)
        x0 = torch.randn_like(chunk)
        tau = torch.rand(len(chunk), device=chunk.device)
        xt = (1 - tau[:, None, None]) * x0 + tau[:, None, None] * chunk
        return F.mse_loss(self.velocity(xt, tau, mem, pad), chunk - x0)

    def sample(self, img: torch.Tensor, text: torch.Tensor, steps: int, noise: torch.Tensor) -> torch.Tensor:
        """Chunks (B, horizon, 3) by Euler integration of the velocity from noise of the same shape."""
        mem, pad = self.tokens(img, text)
        x = noise
        for k in range(steps):
            tau = torch.full((len(img),), k / steps, device=img.device)
            x = x + self.velocity(x, tau, mem, pad) / steps
        return x
