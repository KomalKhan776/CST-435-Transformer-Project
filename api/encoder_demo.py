"""Runs OUR hand-written encoder block (src/transformer.py) on a short toy input for /encoder_attention.

The block is untrained and seeded: the point of this endpoint is to show the mechanics of attention
(rows sum to 1, one matrix per head) and what positional encoding changes, not to show learned
linguistic structure. Without positional encoding the block is permutation-equivariant, so two
copies of the same word get identical attention rows; with it, they differ by position.
"""
from __future__ import annotations

import re
import time
import zlib

import torch

from src.transformer import ToyEncoder

D_MODEL, N_HEADS, VOCAB, MAX_TOKENS = 32, 4, 512, 16
MODEL_NAME = "handwritten-encoder"


def tokenize(text: str) -> list[str]:
    """Lower-cased words and punctuation marks, at most MAX_TOKENS of them."""
    return re.findall(r"[a-z0-9']+|[^\sa-z0-9']", text.lower())[:MAX_TOKENS]


def token_ids(tokens: list[str]) -> torch.Tensor:
    """Map each token to an id with a stable hash (no vocabulary file needed)."""
    return torch.tensor([[zlib.crc32(t.encode()) % VOCAB for t in tokens]])


def build(seed: int, use_positional_encoding: bool) -> ToyEncoder:
    torch.manual_seed(seed)
    return ToyEncoder(VOCAB, D_MODEL, N_HEADS, use_positional_encoding=use_positional_encoding).eval()


def run(text: str, use_positional_encoding: bool, seed: int) -> dict:
    tokens = tokenize(text)
    if not tokens:
        raise ValueError("Give at least one word.")
    model = build(seed, use_positional_encoding)
    t0 = time.perf_counter()
    with torch.inference_mode():
        model.encode(token_ids(tokens))
    latency_ms = (time.perf_counter() - t0) * 1000
    heads = model.block.last_attention[0]  # (H, T, T)
    return {
        "tokens": tokens,
        "attention": heads.mean(0).tolist(),       # head-averaged (T x T); each row sums to 1
        "heads": heads.tolist(),                   # (H x T x T)
        "use_positional_encoding": use_positional_encoding,
        "config": {"d_model": D_MODEL, "n_heads": N_HEADS, "max_tokens": MAX_TOKENS, "seed": seed,
                   "trained": False, "norm": "pre-norm", "source": "src/transformer.py"},
        "latency_ms": latency_ms,
    }
