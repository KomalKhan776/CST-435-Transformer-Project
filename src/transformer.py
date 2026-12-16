"""A hand-written transformer encoder block, written from the equations.

Contents (all typed and documented):

* ``scaled_dot_product_attention``  softmax(Q K^T / sqrt(d_k)) V
* ``MultiHeadAttention``            h parallel attention heads + output projection
* ``sinusoidal_positional_encoding`` the fixed sin/cos table from "Attention Is All You Need"
* ``PositionalEncoding``            adds that table to token embeddings
* ``FeedForward``                   the position-wise MLP (Linear -> GELU -> Linear)
* ``TransformerEncoderBlock``       pre-norm block: x + Attn(LN(x)), then x + MLP(LN(x))
* ``ToyEncoder``                    embedding + optional positional encoding + one block + head,
                                    used by the /encoder_attention endpoint and the benchmark
* ``copy_block_to_torch``           copies our weights into ``torch.nn.TransformerEncoderLayer``
                                    so the two can be compared under matched initialization

Shapes use B = batch, T = sequence length, D = d_model, H = number of heads, d_k = D / H.
Nothing here imports Hugging Face: this is the "from scratch" part of the project.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "scaled_dot_product_attention",
    "MultiHeadAttention",
    "sinusoidal_positional_encoding",
    "PositionalEncoding",
    "FeedForward",
    "TransformerEncoderBlock",
    "ToyEncoder",
    "copy_block_to_torch",
]


def scaled_dot_product_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Optional[Tensor] = None,
    dropout_p: float = 0.0,
    training: bool = False,
) -> tuple[Tensor, Tensor]:
    """Compute softmax(Q K^T / sqrt(d_k)) V.

    Args:
        q: queries, shape (..., T_q, d_k).
        k: keys, shape (..., T_k, d_k).
        v: values, shape (..., T_k, d_v).
        mask: optional boolean tensor broadcastable to (..., T_q, T_k).
            ``True`` means "this position may NOT be attended to" (same convention as
            ``torch.nn.MultiheadAttention``'s boolean masks).
        dropout_p: dropout probability applied to the attention weights.
        training: apply dropout only when True.

    Returns:
        (output, weights): output has shape (..., T_q, d_v); weights has shape
        (..., T_q, T_k) and every row (last axis) sums to 1.
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)  # (..., T_q, T_k)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)  # normalise over the keys: each query's weights sum to 1
    if dropout_p > 0.0 and training:
        weights = F.dropout(weights, p=dropout_p)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention: MultiHead(X) = Concat(head_1..head_H) W_O,
    where head_i = Attention(X W_Q^i, X W_K^i, X W_V^i).

    The H heads are computed in one batched matrix multiply by projecting to D features
    and reshaping to (B, H, T, d_k).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, bias: bool = True) -> None:
        """Create the four projection matrices.

        Args:
            d_model: model width D. Must be divisible by ``n_heads``.
            n_heads: number of attention heads H.
            dropout: dropout on the attention weights (0 disables it).
            bias: whether the projections have a bias term.
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.dropout = dropout
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        self.w_o = nn.Linear(d_model, d_model, bias=bias)

    def _split(self, x: Tensor) -> Tensor:
        """(B, T, D) -> (B, H, T, d_k)."""
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.d_k).transpose(1, 2)

    def forward(self, x: Tensor, key_padding_mask: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        """Run self-attention over ``x``.

        Args:
            x: input of shape (B, T, D).
            key_padding_mask: optional boolean (B, T); True marks padding tokens to ignore.

        Returns:
            (output, weights): output (B, T, D); weights (B, H, T, T), rows sum to 1.
        """
        b, t, _ = x.shape
        q, k, v = self._split(self.w_q(x)), self._split(self.w_k(x)), self._split(self.w_v(x))
        mask = None
        if key_padding_mask is not None:
            mask = key_padding_mask[:, None, None, :]  # broadcast over heads and queries
        out, weights = scaled_dot_product_attention(q, k, v, mask, self.dropout, self.training)
        out = out.transpose(1, 2).reshape(b, t, self.d_model)  # concatenate the heads
        return self.w_o(out), weights


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> Tensor:
    """Return the fixed (seq_len, d_model) table
    PE[pos, 2i] = sin(pos / 10000^(2i/D)),  PE[pos, 2i+1] = cos(pos / 10000^(2i/D)).

    Args:
        seq_len: number of positions T.
        d_model: model width D (an odd D is supported; the last column is a sine).

    Returns:
        Float tensor of shape (seq_len, d_model) with values in [-1, 1].
    """
    position = torch.arange(seq_len, dtype=torch.float32)[:, None]  # (T, 1)
    div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(seq_len, d_model)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
    return pe


class PositionalEncoding(nn.Module):
    """Adds the sinusoidal table to a (B, T, D) input. It has no trainable parameters."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        """Pre-compute the table for up to ``max_len`` positions."""
        super().__init__()
        self.register_buffer("pe", sinusoidal_positional_encoding(max_len, d_model), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """Return x + PE[:T]."""
        t = x.size(1)
        if t > self.pe.size(0):
            raise ValueError(f"sequence length {t} exceeds max_len {self.pe.size(0)}")
        return x + self.pe[:t].to(x.dtype)


class FeedForward(nn.Module):
    """Position-wise MLP applied to every token independently: Linear(D, F) -> GELU -> Linear(F, D)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        """Args: model width D, hidden width F, dropout after the activation."""
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """(B, T, D) -> (B, T, D)."""
        return self.linear2(self.dropout(F.gelu(self.linear1(x))))


class TransformerEncoderBlock(nn.Module):
    """One pre-norm transformer encoder block:

        h   = x + Dropout(MultiHeadAttention(LayerNorm_1(x)))
        out = h + Dropout(FeedForward(LayerNorm_2(h)))

    Pre-norm (LayerNorm before each sub-layer, residual added after) is what GPT-2 and most
    modern models use; it trains more stably than the original post-norm layout. This matches
    ``torch.nn.TransformerEncoderLayer(norm_first=True, activation="gelu", batch_first=True)``.

    After each forward pass the attention weights are kept in ``self.last_attention``
    with shape (B, H, T, T), so the API can return them as a heatmap.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: Optional[int] = None, dropout: float = 0.0,
                 layer_norm_eps: float = 1e-5) -> None:
        """Args: model width D, heads H, MLP width (default 4*D), dropout, LayerNorm epsilon."""
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.mlp = FeedForward(d_model, d_ff, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.last_attention: Optional[Tensor] = None

    def forward(self, x: Tensor, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        """Apply the block to x of shape (B, T, D); returns the same shape."""
        attn_out, weights = self.attn(self.norm1(x), key_padding_mask)
        self.last_attention = weights.detach()
        x = x + self.dropout1(attn_out)  # residual connection 1
        x = x + self.dropout2(self.mlp(self.norm2(x)))  # residual connection 2
        return x


class ToyEncoder(nn.Module):
    """Token embedding -> (optional) sinusoidal positional encoding -> one encoder block -> linear head.

    ``block`` can be our ``TransformerEncoderBlock`` or a ``torch.nn.TransformerEncoderLayer``
    (with batch_first=True), which is how the benchmark compares the two with everything else equal.
    """

    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_out: Optional[int] = None,
                 use_positional_encoding: bool = True, max_len: int = 512,
                 block: Optional[nn.Module] = None) -> None:
        """Build the model. ``n_out`` defaults to ``vocab_size`` (per-token classification)."""
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.use_positional_encoding = use_positional_encoding
        self.pos = PositionalEncoding(d_model, max_len)
        self.block = block if block is not None else TransformerEncoderBlock(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_out or vocab_size)

    def encode(self, ids: Tensor) -> Tensor:
        """(B, T) token ids -> (B, T, D) hidden states after the block."""
        x = self.embed(ids)
        if self.use_positional_encoding:
            x = self.pos(x)
        return self.block(x)

    def forward(self, ids: Tensor) -> Tensor:
        """(B, T) token ids -> (B, T, n_out) logits."""
        return self.head(self.norm(self.encode(ids)))


@torch.no_grad()
def copy_block_to_torch(ours: TransformerEncoderBlock, theirs: nn.TransformerEncoderLayer) -> None:
    """Copy our block's weights into a ``torch.nn.TransformerEncoderLayer`` (matched initialization).

    PyTorch stores W_Q, W_K, W_V stacked in one ``in_proj_weight`` of shape (3D, D).
    After copying, both modules compute the same function (tested in tests/test_transformer.py).
    """
    a = ours.attn
    theirs.self_attn.in_proj_weight.copy_(torch.cat([a.w_q.weight, a.w_k.weight, a.w_v.weight], dim=0))
    theirs.self_attn.in_proj_bias.copy_(torch.cat([a.w_q.bias, a.w_k.bias, a.w_v.bias], dim=0))
    theirs.self_attn.out_proj.weight.copy_(a.w_o.weight)
    theirs.self_attn.out_proj.bias.copy_(a.w_o.bias)
    theirs.linear1.weight.copy_(ours.mlp.linear1.weight)
    theirs.linear1.bias.copy_(ours.mlp.linear1.bias)
    theirs.linear2.weight.copy_(ours.mlp.linear2.weight)
    theirs.linear2.bias.copy_(ours.mlp.linear2.bias)
    theirs.norm1.load_state_dict(ours.norm1.state_dict())
    theirs.norm2.load_state_dict(ours.norm2.state_dict())
