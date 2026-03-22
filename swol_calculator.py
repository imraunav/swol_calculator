from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Config:
    dim: int = 128
    num_heads: int = 4
    dropout_p: float = 0.1
    max_len: int = 512
    base_period: int = 10_000
    vocab_size: int = 32
    ffn_mult: int = 4
    num_blocks: int = 6
    padding_idx: int | None = None


def rotate_half(x: torch.Tensor):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.concat((-x2, x1), dim=-1)


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        dim = config.dim // config.num_heads
        angle = 1.0 / (config.base_period ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(0, config.max_len)
        theta = torch.outer(t, angle)
        sin = torch.sin(theta)
        cos = torch.cos(theta)
        sin = torch.cat((sin, sin), dim=-1)
        cos = torch.cat((cos, cos), dim=-1)
        sin = sin[None, None, ...]  # (n, h, t, d//2)
        cos = cos[None, None, ...]
        self.register_buffer("sin", sin, persistent=False)
        self.register_buffer("cos", cos, persistent=False)

    def forward(self, x, timestamps=None):
        n, h, t, d = x.shape

        if timestamps is None:
            cos = self.cos[..., :t, :]  # type: ignore
            sin = self.sin[..., :t, :]  # type: ignore
        else:
            cos = self.cos[..., timestamps, :]  # type: ignore
            sin = self.sin[..., timestamps, :]  # type: ignore

        x_rot = x * cos + rotate_half(x) * sin
        return x_rot


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        dim = config.dim
        self.num_heads = config.num_heads
        assert dim % self.num_heads == 0
        self.head_dim = dim // self.num_heads
        self.dropout_p = config.dropout_p

        self.to_qkv = nn.Linear(dim, dim * 3)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.to_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(self.dropout_p)

    def forward(self, x, rope_fn, mask=None):
        n, t, d = x.shape
        qkv = self.to_qkv(x)
        qkv = qkv.view(n, t, self.num_heads, self.head_dim * 3).transpose(2, 1)
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        q = rope_fn(self.q_norm(q))
        k = rope_fn(self.k_norm(k))

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=mask is None,  # don't set both `mask` and `is_causal`
            dropout_p=(self.dropout_p if self.training else 0.0),
        )
        out = out.transpose(2, 1).reshape(n, t, d)
        return self.dropout(self.to_proj(out))


class TransformerBlock(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config

        self.mha = MultiHeadSelfAttention(config)
        self.ffn = nn.Sequential(
            nn.Linear(config.dim, config.dim * config.ffn_mult),
            nn.SiLU(inplace=True),
            nn.Linear(config.dim * config.ffn_mult, config.dim),
        )
        self.norm1 = nn.RMSNorm(config.dim)
        self.norm2 = nn.RMSNorm(config.dim)

    def forward(self, x, rope_fn):
        x = x + self.mha(self.norm1(x), rope_fn)
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerBlockSequential(nn.Sequential):
    def forward(self, x, rope_fn):
        for module in self:
            x = module(x, rope_fn)
        return x


class SwolCalculator(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.padding_idx = config.padding_idx

        self.embedding = nn.Embedding(
            config.vocab_size,
            config.dim,
            padding_idx=self.padding_idx,
        )
        self.rope = RotaryPositionalEmbedding(config)
        self.blocks = TransformerBlockSequential(
            *(TransformerBlock(config) for _ in range(config.num_blocks))
        )

        self.head = nn.Linear(config.dim, config.vocab_size)

    def forward(self, x, targets=None):
        h = self.embedding(x)

        h = self.blocks(h, self.rope)
        logits = self.head(h)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]),
                targets.view(-1),
                ignore_index=(
                    self.padding_idx if self.padding_idx is not None else -100
                ),
            )
        return logits, loss
