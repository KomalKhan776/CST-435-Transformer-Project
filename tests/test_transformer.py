"""Unit tests for the hand-written encoder block (src/transformer.py).

Required by the brief: (a) output shape == input shape, (b) attention weights sum to 1 along
the key axis, (c) gradients flow end to end, (d) permutation-equivariant only without
positional encoding. Extra: the block computes exactly what torch.nn.TransformerEncoderLayer
computes once the weights are copied across, and every public function is typed and documented.
"""
from __future__ import annotations

import inspect

import pytest
import torch
from torch import nn

import src.transformer as T
from src.transformer import (
    MultiHeadAttention,
    PositionalEncoding,
    ToyEncoder,
    TransformerEncoderBlock,
    copy_block_to_torch,
    scaled_dot_product_attention,
    sinusoidal_positional_encoding,
)

B, L, D, H = 3, 7, 32, 4


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def block() -> TransformerEncoderBlock:
    return TransformerEncoderBlock(D, H).eval()


# (a) shape ---------------------------------------------------------------------------------
def test_output_shape_matches_input_shape() -> None:
    x = torch.randn(B, L, D)
    assert block()(x).shape == x.shape


def test_attention_weights_shape_is_batch_heads_seq_seq() -> None:
    blk = block()
    blk(torch.randn(B, L, D))
    assert blk.last_attention.shape == (B, H, L, L)


# (b) attention rows sum to 1 ---------------------------------------------------------------
def test_attention_weights_sum_to_one_over_keys() -> None:
    blk = block()
    blk(torch.randn(B, L, D))
    sums = blk.last_attention.sum(dim=-1)  # sum over the key axis
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6)
    assert (blk.last_attention >= 0).all()


def test_attention_sums_to_one_with_padding_mask_and_ignores_padding() -> None:
    mha = MultiHeadAttention(D, H).eval()
    pad = torch.zeros(B, L, dtype=torch.bool)
    pad[:, -2:] = True  # last two tokens are padding
    _, w = mha(torch.randn(B, L, D), key_padding_mask=pad)
    assert torch.allclose(w.sum(-1), torch.ones(B, H, L), atol=1e-6)
    assert torch.all(w[..., -2:] == 0)


def test_scaled_dot_product_matches_formula() -> None:
    q, k, v = torch.randn(2, 5, 8), torch.randn(2, 6, 8), torch.randn(2, 6, 3)
    out, w = scaled_dot_product_attention(q, k, v)
    expected_w = torch.softmax(q @ k.transpose(-2, -1) / 8 ** 0.5, dim=-1)
    assert torch.allclose(w, expected_w, atol=1e-6)
    assert torch.allclose(out, expected_w @ v, atol=1e-6)


# (c) gradients flow end to end ---------------------------------------------------------------
def test_gradient_flows_to_input_and_every_parameter() -> None:
    model = ToyEncoder(vocab_size=20, d_model=D, n_heads=H)
    x = torch.randn(B, L, D, requires_grad=True)
    model.block(x).pow(2).mean().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    for name, p in model.block.named_parameters():
        assert p.grad is not None, f"no gradient reached {name}"
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, f"zero gradient for {name}"


def test_full_toy_encoder_gradient_reaches_embedding() -> None:
    model = ToyEncoder(vocab_size=20, d_model=D, n_heads=H)
    ids = torch.randint(0, 20, (B, L))
    loss = nn.functional.cross_entropy(model(ids).reshape(-1, 20), ids.reshape(-1))
    loss.backward()
    assert model.embed.weight.grad.abs().sum() > 0


# (d) permutation equivariance --------------------------------------------------------------
def test_block_is_permutation_equivariant_without_positional_encoding() -> None:
    blk = block()
    x = torch.randn(B, L, D)
    perm = torch.randperm(L)
    assert torch.allclose(blk(x[:, perm]), blk(x)[:, perm], atol=1e-5)


def test_not_permutation_equivariant_with_positional_encoding() -> None:
    blk, pe = block(), PositionalEncoding(D)
    x = torch.randn(B, L, D)
    perm = torch.tensor([6, 5, 4, 3, 2, 1, 0])
    permuted_then_encoded = blk(pe(x[:, perm]))
    encoded_then_permuted = blk(pe(x))[:, perm]
    assert not torch.allclose(permuted_then_encoded, encoded_then_permuted, atol=1e-3)


def test_toy_encoder_flag_controls_equivariance() -> None:
    ids = torch.randint(0, 20, (1, L))
    perm = torch.randperm(L)
    for use_pe, expect_equivariant in [(False, True), (True, False)]:
        torch.manual_seed(1)
        m = ToyEncoder(20, D, H, use_positional_encoding=use_pe).eval()
        same = torch.allclose(m(ids[:, perm]), m(ids)[:, perm], atol=1e-5)
        assert same == expect_equivariant


# positional encoding ------------------------------------------------------------------------
def test_sinusoidal_table_matches_paper_formula() -> None:
    pe = sinusoidal_positional_encoding(50, 16)
    assert pe.shape == (50, 16)
    pos, i = 7, 3
    angle = torch.tensor(pos / 10000 ** (2 * i / 16))
    assert torch.isclose(pe[pos, 2 * i], torch.sin(angle), atol=1e-6)
    assert torch.isclose(pe[pos, 2 * i + 1], torch.cos(angle), atol=1e-6)
    assert torch.all(pe[0, 1::2] == 1) and torch.all(pe[0, 0::2] == 0)


def test_sinusoidal_table_odd_width() -> None:
    assert sinusoidal_positional_encoding(4, 7).shape == (4, 7)


def test_bad_head_count_is_rejected() -> None:
    with pytest.raises(ValueError):
        MultiHeadAttention(30, 4)


# matches PyTorch's reference layer ------------------------------------------------------------
def test_matches_torch_transformer_encoder_layer_with_copied_weights() -> None:
    ours = TransformerEncoderBlock(D, H, d_ff=64).eval()
    theirs = nn.TransformerEncoderLayer(D, H, dim_feedforward=64, dropout=0.0, activation="gelu",
                                        batch_first=True, norm_first=True).eval()
    copy_block_to_torch(ours, theirs)
    x = torch.randn(B, L, D)
    with torch.no_grad():
        assert torch.allclose(ours(x), theirs(x), atol=1e-5)


# typed and documented -----------------------------------------------------------------------
def test_every_public_function_and_method_is_typed_and_documented() -> None:
    for name in T.__all__:
        obj = getattr(T, name)
        assert inspect.getdoc(obj), f"{name} has no docstring"
        funcs = [obj] if inspect.isfunction(obj) else [
            f for n, f in vars(obj).items() if inspect.isfunction(f) and (not n.startswith("_") or n == "__init__")]
        for f in funcs:
            assert inspect.getdoc(f), f"{name}.{f.__name__} has no docstring"
            sig = inspect.signature(f)
            assert sig.return_annotation is not inspect.Signature.empty, f"{f.__qualname__} has no return type"
            for p in sig.parameters.values():
                if p.name != "self":
                    assert p.annotation is not inspect.Parameter.empty, f"{f.__qualname__}({p.name}) untyped"
