"""Decoders, learned encoder (upper-bound control) and discriminators for v3."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(8, c), nn.LeakyReLU(.2), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return F.leaky_relu(x + self.body(x), .2)


class SelfAttention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.norm, self.qkv, self.proj, self.heads = nn.GroupNorm(8, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1), heads
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        out = F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class Stage(nn.Module):
    """upsample -> conv -> norm (FiLM from the code when enabled) -> act -> residual [-> attention]."""

    def __init__(self, cin, cout, code_dim, residual, film, attention):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm = nn.GroupNorm(8, cout, affine=not film)
        self.film = nn.Linear(code_dim, 2 * cout) if film else None
        if film:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        self.res = Res(cout) if residual else None
        self.attn = SelfAttention(cout) if attention else None

    def forward(self, x, code):
        x = self.norm(self.conv(F.interpolate(x, scale_factor=2, mode="nearest")))
        if self.film is not None:
            gamma, beta = self.film(code).chunk(2, 1)
            x = x * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
        x = F.leaky_relu(x, .2)
        if self.res is not None:
            x = self.res(x)
        return self.attn(x) if self.attn is not None else x


class Decoder(nn.Module):
    """Same shape family as v2's conv/residual decoder (so L0 reproduces v2), plus FiLM and attention options."""

    def __init__(self, code_dim, size=128, base_channels=256, residual=True, film=False, attention_at=None):
        super().__init__()
        if size not in {32, 64, 128, 256}:
            raise ValueError("image_size must be 32/64/128/256")
        self.stem = nn.Sequential(nn.Linear(code_dim, base_channels * 16), nn.Unflatten(1, (base_channels, 4, 4)), nn.LeakyReLU(.2))
        stages, c, res = [], base_channels, 4
        while res < size:
            nxt = max(32, c // 2)
            res *= 2
            stages.append(Stage(c, nxt, code_dim, residual, film, attention_at is not None and res == attention_at))
            c = nxt
        self.stages = nn.ModuleList(stages)
        self.out = nn.Conv2d(c, 3, 3, padding=1)

    @property
    def last_weight(self):
        return self.out.weight

    def forward(self, code):
        x = self.stem(code)
        for stage in self.stages:
            x = stage(x, code)
        return torch.tanh(self.out(x))


class LearnedEncoder(nn.Module):
    """Image -> code. Used for arm E10, an end-to-end autoencoder that bounds what any frozen code could achieve."""

    def __init__(self, size=64, code_dim=512, channels=64):
        super().__init__()
        layers, c, res = [nn.Conv2d(3, channels, 3, padding=1), nn.LeakyReLU(.2)], channels, size
        while res > 4:
            nxt = min(256, c * 2)
            layers += [nn.Conv2d(c, nxt, 4, 2, 1), nn.GroupNorm(8, nxt), nn.LeakyReLU(.2)]
            c, res = nxt, res // 2
        self.body = nn.Sequential(*layers, nn.Flatten(), nn.Linear(c * 16, code_dim))

    def forward(self, x):
        return self.body(x)


class PatchDiscriminator(nn.Module):
    """Spectral-norm PatchGAN. With code_dim set it is a projection discriminator conditioned on the input code."""

    def __init__(self, size=128, channels=64, code_dim=None):
        super().__init__()
        n = max(3, int(math.log2(size)) - 4)
        blocks, c_in = [], 3
        for i in range(n):
            c_out = min(512, channels * 2 ** i)
            blocks.append(nn.Sequential(spectral_norm(nn.Conv2d(c_in, c_out, 4, 2, 1)), nn.LeakyReLU(.2)))
            c_in = c_out
        blocks.append(nn.Sequential(spectral_norm(nn.Conv2d(c_in, c_in, 3, 1, 1)), nn.LeakyReLU(.2)))
        self.blocks = nn.ModuleList(blocks)
        self.head = spectral_norm(nn.Conv2d(c_in, 1, 1))
        self.embed = spectral_norm(nn.Linear(code_dim, c_in)) if code_dim else None
        self.scale = 1 / math.sqrt(c_in)

    def forward(self, x, code=None, features=False):
        feats = []
        for block in self.blocks:
            x = block(x)
            feats.append(x)
        logits = self.head(x)
        if self.embed is not None:
            if code is None:
                raise ValueError("Conditional discriminator needs the code")
            logits = logits + (self.embed(code)[:, :, None, None] * x).sum(1, keepdim=True) * self.scale
        return (logits, feats) if features else logits


def build_decoder(cfg, code_dim, size):
    d = cfg["decoder"]
    return Decoder(code_dim, size, d.get("base_channels", 256), d.get("residual", True), d.get("film", False), d.get("attention_at"))
