"""Tiny, randomly initialised BERT / GPT-2 / T5 models with a tiny word-level tokenizer.

They have the same classes and code paths as the real checkpoints (DistilBERT, DistilGPT-2, T5-small)
but take a few MB and need no internet, so CI can exercise api/models.py end to end. Their outputs
are nonsense words, which is fine: the tests check shapes, types and logging, not language quality.
"""
from __future__ import annotations

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (DistilBertConfig, DistilBertForMaskedLM, GPT2Config, GPT2LMHeadModel,
                          PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration)

from api.models import LoadedModel

WORDS = ("the a cat dog sat on mat team wants demo model fast slow text summary data logged every compare three "
         "transformer architectures learning development engineering leadership latency numbers which job so "
         "is was it and of to in for . , summarize :").split()
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "</s>"]


def tokenizer() -> PreTrainedTokenizerFast:
    vocab = {t: i for i, t in enumerate(SPECIALS + WORDS)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                                   sep_token="[SEP]", mask_token="[MASK]", eos_token="</s>")


def loader(key: str, model_id: str, dtype: torch.dtype) -> LoadedModel:
    torch.manual_seed(0)
    tok = tokenizer()
    v = len(tok)
    if key == "bert":
        model = DistilBertForMaskedLM(DistilBertConfig(vocab_size=v, dim=32, hidden_dim=64, n_layers=2, n_heads=2,
                                                       max_position_embeddings=512, pad_token_id=0))
    elif key == "gpt2":
        model = GPT2LMHeadModel(GPT2Config(vocab_size=v, n_embd=32, n_layer=2, n_head=2, n_positions=1024,
                                           bos_token_id=5, eos_token_id=5, pad_token_id=5))
    else:
        model = T5ForConditionalGeneration(T5Config(vocab_size=v, d_model=32, d_ff=64, d_kv=16, num_layers=2,
                                                    num_heads=2, decoder_start_token_id=0, pad_token_id=0,
                                                    eos_token_id=5))
    return LoadedModel(key, model_id, tok, model.to(dtype).eval())
