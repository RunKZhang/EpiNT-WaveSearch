"""Inference-only EpiNT encoder for the fixed 12-patch retrieval window."""
import math

import torch
from torch import nn


class PatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(256, 512)
        self.cls_embed = nn.Parameter(torch.zeros(512))

    def forward(self, signal):
        patches = self.proj(signal.unfold(-1, 256, 256))
        return torch.cat((self.cls_embed.expand(signal.size(0), 1, -1), patches), dim=1)


class RotaryAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_q = nn.Linear(512, 512)
        self.w_k = nn.Linear(512, 512)
        self.w_v = nn.Linear(512, 512)
        self.w_concat = nn.Linear(512, 512)
        inverse = 1 / (10000.0 ** (torch.arange(0, 64, 2) / 64))
        angles = torch.outer(torch.arange(13), inverse)
        self.register_buffer("rotation", torch.polar(torch.ones_like(angles), angles), persistent=False)

    def heads(self, values):
        return values.reshape(values.size(0), 13, 8, 64).transpose(1, 2)

    def rotate(self, values):
        pairs = torch.view_as_complex(values.unflatten(-1, (32, 2)))
        return torch.view_as_real(pairs * self.rotation).flatten(-2)

    def forward(self, x):
        query = self.rotate(self.heads(self.w_q(x)))
        key = self.rotate(self.heads(self.w_k(x)))
        value = self.heads(self.w_v(x))
        scores = (query @ key.transpose(-1, -2)) / math.sqrt(64)
        context = scores.softmax(dim=-1) @ value
        return self.w_concat(context.transpose(1, 2).reshape_as(x))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(512, 2048)
        self.linear2 = nn.Linear(2048, 512)

    def forward(self, x):
        return self.linear2(self.linear1(x).relu())


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = RotaryAttention()
        self.ffn = FeedForward()
        # The checkpoint normalizes jointly over positions and features.
        self.norm1 = nn.LayerNorm((13, 512))
        self.norm2 = nn.LayerNorm((13, 512))

    def forward(self, x):
        x = self.norm1(self.attention(x) + x)
        return self.norm2(self.ffn(x) + x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.InstanceNorm1d(1, affine=True)
        self.embed = PatchEmbedding()
        self.transformer_encoder = nn.Sequential(*(EncoderLayer() for _ in range(6)))

    def forward(self, x):
        tokens = self.embed(self.norm(x[:, None, :])[:, 0])
        return self.transformer_encoder(tokens)[:, 1:]
