"""Vision Transformer for classification, as in Dosovitskiy et al., https://arxiv.org/abs/2010.11929.

Derived from https://github.com/tintn/vision-transformer-from-scratch, MIT License, Copyright (c) 2023 Tin Nguyen.
Corrected and changed by Eunsol Choi; docs/audit.md lists what was wrong.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ViTConfig:
    """Every setting is explicit, and impossible combinations are refused."""

    image_size: int = 64
    patch_size: int = 8
    channels: int = 3
    num_classes: int = 9
    hidden_size: int = 96
    depth: int = 4
    heads: int = 4
    mlp_size: int = 384
    qkv_bias: bool = True
    dropout: float = 0.0
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-6
    initializer_range: float = 0.02

    def __post_init__(self):
        for name in ("image_size", "patch_size", "channels", "num_classes", "hidden_size", "depth", "heads", "mlp_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        for name in ("dropout", "attention_dropout"):
            if not 0.0 <= getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be at least 0 and below 1, got {getattr(self, name)!r}")
        for name in ("layer_norm_eps", "initializer_range"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be above 0, got {getattr(self, name)!r}")
        if self.hidden_size % self.heads:
            raise ValueError(f"hidden_size {self.hidden_size} is not divisible by heads {self.heads}")
        if self.image_size % self.patch_size:
            raise ValueError(f"image_size {self.image_size} is not divisible by patch_size {self.patch_size}; the rest would be lost")

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class PatchEmbedding(nn.Module):
    """Cut the image into patches, project each one linearly, put [CLS] in front, and add positions."""

    def __init__(self, config: ViTConfig):
        super().__init__()
        # A convolution whose stride equals its size is one linear map, applied to every patch.
        self.projection = nn.Conv2d(config.channels, config.hidden_size, kernel_size=config.patch_size, stride=config.patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.pos_embedding = nn.Parameter(torch.zeros(1, 1 + config.num_patches, config.hidden_size))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        patches = self.projection(images).flatten(2).transpose(1, 2)  # (batch, patches, hidden), row by row
        tokens = torch.cat((self.cls_token.expand(len(images), -1, -1), patches), dim=1)
        return self.dropout(tokens + self.pos_embedding)


class MultiHeadAttention(nn.Module):
    """Self-attention of all heads in one matrix product."""

    def __init__(self, config: ViTConfig):
        super().__init__()
        self.heads, self.head_size = config.heads, config.hidden_size // config.heads
        self.attention_dropout = config.attention_dropout
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.qkv_bias)
        self.output_projection = nn.Linear(config.hidden_size, config.hidden_size)
        self.output_dropout = nn.Dropout(config.dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        return self.qkv(x).view(batch, tokens, 3, self.heads, self.head_size).permute(2, 0, 3, 1, 4)  # (qkv, batch, heads, tokens, head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        query, key, value = self._split(x)
        # softmax(query @ key.T / sqrt(head_size)) @ value; the tests compare it with this formula written out
        out = F.scaled_dot_product_attention(query, key, value, dropout_p=self.attention_dropout if self.training else 0.0)
        return self.output_dropout(self.output_projection(out.transpose(1, 2).flatten(2)))

    def attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, heads, tokens, tokens): how much each token takes from every other."""
        query, key, _ = self._split(x)
        return torch.softmax(query @ key.transpose(-1, -2) * self.head_size**-0.5, dim=-1)


class MLP(nn.Module):
    """Two linear layers with GELU between them. The block normalizes the input, so there is no LayerNorm here."""

    def __init__(self, config: ViTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.hidden_size, config.mlp_size), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(config.mlp_size, config.hidden_size), nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Equations 2 and 3 of the paper: LayerNorm before each part, and a residual connection around it."""

    def __init__(self, config: ViTConfig):
        super().__init__()
        self.layernorm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layernorm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mha = MultiHeadAttention(config)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mha(self.layernorm1(x))
        return x + self.mlp(self.layernorm2(x))


class TransformerEncoder(nn.Module):
    def __init__(self, config: ViTConfig):
        super().__init__()
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.depth))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class ViT(nn.Module):
    """Images (batch, channels, image_size, image_size) to logits (batch, num_classes)."""

    def __init__(self, config: ViTConfig):
        super().__init__()
        self.config = config
        self.embedding = PatchEmbedding(config)
        self.encoder = TransformerEncoder(config)
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)  # equation 4
        self.classifier = nn.Linear(config.hidden_size, config.num_classes)
        self.apply(self._init_weights)
        nn.init.normal_(self.embedding.pos_embedding, std=config.initializer_range)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        check_images(images, self.config.channels, self.config.image_size)
        tokens = self.encoder(self.embedding(images))
        return self.classifier(self.norm(tokens[:, 0]))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.normal_(module.weight, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def check_images(images: torch.Tensor, channels: int, size: int) -> None:
    if not images.is_floating_point():
        raise TypeError(f"images must be floating point, got {images.dtype}")
    if images.dim() != 4:
        raise ValueError(f"images need 4 dimensions (batch, channels, height, width), got {tuple(images.shape)}")
    if len(images) == 0:
        raise ValueError("images need at least one row")
    if images.shape[1] != channels:
        raise ValueError(f"this model takes {channels} channels, got {images.shape[1]}")
    if images.shape[2:] != (size, size):
        raise ValueError(f"this model takes {size}x{size} images, got {images.shape[2]}x{images.shape[3]}")
