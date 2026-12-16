"""The three pretrained transformer archetypes and the code that runs them.

* BERT  (encoder-only)    -> fill a masked token          AutoModelForMaskedLM
* GPT-2 (decoder-only)    -> continue the text            AutoModelForCausalLM
* T5    (encoder-decoder) -> summarize                    AutoModelForSeq2SeqLM

Models are loaded lazily (on their first request), kept in a small least-recently-used cache
(MAX_LOADED_MODELS), and run one request at a time behind a lock so memory never spikes above
one forward pass. ``latency_ms`` measures tokenize + model + decode only; the time to load a
model from disk is reported separately as ``load_ms``, so a cold start never inflates the
latency numbers that go into Supabase.
"""
from __future__ import annotations

import ctypes
import gc
import re
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import torch

from api.config import Settings

KEYS = ("bert", "gpt2", "t5")
TASKS = {"bert": "fill-mask", "gpt2": "text-generation", "t5": "summarization"}

_STOPWORDS = set("""
about above after again against also because been before being below between both could does doing down during
each from further have having here hers herself himself into itself just more most myself only other ours ourselves
over same should some such than that their theirs them themselves then there these they this those through under
until very were what when where which while whom will with would your yours yourself yourselves
""".split())


class InputError(ValueError):
    """The request text cannot be used for this task (returned to the caller as HTTP 422)."""


@dataclass
class LoadedModel:
    key: str
    model_id: str
    tokenizer: Any
    model: Any


@dataclass
class RunResult:
    payload: dict[str, Any]     # task-specific fields for the response
    log_output: str             # what is written to inferences.output
    latency_ms: float           # server-side inference time (excludes loading)
    load_ms: float              # time spent loading the model for this request (0 when warm)
    cold_start: bool


def _default_loader(key: str, model_id: str, dtype: torch.dtype) -> LoadedModel:
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoModelForSeq2SeqLM, AutoTokenizer

    cls = {"bert": AutoModelForMaskedLM, "gpt2": AutoModelForCausalLM, "t5": AutoModelForSeq2SeqLM}[key]
    try:  # use the files downloaded at build time without asking the internet first
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = cls.from_pretrained(model_id, torch_dtype=dtype, local_files_only=True)
    except OSError:  # not downloaded yet (e.g. first local run): fetch from the Hugging Face Hub
        tok = AutoTokenizer.from_pretrained(model_id)
        model = cls.from_pretrained(model_id, torch_dtype=dtype)
    return LoadedModel(key, model_id, tok, model.eval())


def _encode(tok: Any, text: str) -> dict[str, torch.Tensor]:
    """Tokenize to 512 tokens max and keep only the inputs all three model types accept."""
    enc = tok(text, return_tensors="pt", truncation=True, max_length=512)
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}


def _release_memory() -> None:
    gc.collect()
    if sys.platform.startswith("linux"):
        try:  # hand freed memory back to the OS so Render's memory meter goes down too
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


class ModelRegistry:
    """Lazy, size-limited cache of the three models; one inference at a time."""

    def __init__(self, settings: Settings,
                 loader: Callable[[str, str, torch.dtype], LoadedModel] = _default_loader) -> None:
        self.settings = settings
        self.model_ids = {"bert": settings.bert_model, "gpt2": settings.gpt2_model, "t5": settings.t5_model}
        self.dtype = torch.bfloat16 if settings.model_dtype.lower() in {"bfloat16", "bf16"} else torch.float32
        self._loader = loader
        self._cache: OrderedDict[str, LoadedModel] = OrderedDict()
        self.lock = threading.Lock()
        if settings.torch_threads > 0:
            torch.set_num_threads(settings.torch_threads)

    def loaded(self) -> list[str]:
        return [self.model_ids[k] for k in self._cache]

    def _get(self, key: str) -> tuple[LoadedModel, bool, float]:
        """Return (model, cold_start, load_ms). Caller must hold self.lock."""
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key], False, 0.0
        while len(self._cache) >= self.settings.max_loaded_models:
            self._cache.popitem(last=False)  # evict the least recently used model
            _release_memory()
        t0 = time.perf_counter()
        lm = self._loader(key, self.model_ids[key], self.dtype)
        load_ms = (time.perf_counter() - t0) * 1000
        self._cache[key] = lm
        return lm, True, load_ms

    def run(self, key: str, fn: Callable[[LoadedModel], tuple[dict[str, Any], str]]) -> RunResult:
        with self.lock:
            lm, cold, load_ms = self._get(key)
            t0 = time.perf_counter()
            with torch.inference_mode():
                payload, log_output = fn(lm)
            latency_ms = (time.perf_counter() - t0) * 1000
        return RunResult(payload, log_output, latency_ms, load_ms, cold)


# ---------------------------------------------------------------------------------------------
# BERT: fill-mask
# ---------------------------------------------------------------------------------------------
def auto_mask(text: str, mask_token: str) -> tuple[str, str | None]:
    """If ``text`` has no mask token, hide one informative word so BERT has something to predict.

    Picks the longest non-stopword (4+ letters) in the first sentence; ties go to the earliest.
    Returns (masked_text, masked_word); masked_word is None when the text already had a mask.
    """
    if mask_token in text:
        return text, None
    first_sentence = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    candidates = [m for m in re.finditer(r"[A-Za-z]{4,}", first_sentence) if m.group().lower() not in _STOPWORDS]
    if not candidates:
        candidates = list(re.finditer(r"[A-Za-z]+", first_sentence))
    if not candidates:
        raise InputError("The text has no words to mask. Add [MASK] where BERT should fill in a word.")
    best = max(candidates, key=lambda m: (len(m.group()), -m.start()))
    offset = text.find(first_sentence)
    start, end = offset + best.start(), offset + best.end()
    return text[:start] + mask_token + text[end:], best.group()


def fill_mask(lm: LoadedModel, text: str, top_k: int) -> tuple[dict[str, Any], str]:
    tok = lm.tokenizer
    mask = tok.mask_token
    text = text.replace("<mask>", mask)
    if text.count(mask) > 1:
        raise InputError("Use exactly one [MASK] token; BERT fill-mask predicts one position at a time here.")
    enc = _encode(tok, text)
    positions = (enc["input_ids"][0] == tok.mask_token_id).nonzero()
    if len(positions) == 0:
        raise InputError("The [MASK] token is past BERT's 512-token limit. Move it earlier or shorten the text.")
    pos = positions[0].item()
    logits = lm.model(**enc).logits[0, pos].float()
    probs = torch.softmax(logits, dim=-1)
    scores, ids = probs.topk(top_k)
    predictions = []
    for score, idx in zip(scores.tolist(), ids.tolist()):
        token_str = tok.decode([idx]).strip()
        predictions.append({"token_str": token_str, "score": round(score, 6),
                            "sequence": text.replace(mask, token_str, 1)})
    # Only the predicted tokens are logged, never the full sequence (that would contain the input).
    log_output = ", ".join(f"{p['token_str']}:{p['score']:.4f}" for p in predictions)
    return {"predictions": predictions}, log_output


# ---------------------------------------------------------------------------------------------
# GPT-2: continue text
# ---------------------------------------------------------------------------------------------
def continue_text(lm: LoadedModel, text: str, max_new_tokens: int, seed: int) -> tuple[dict[str, Any], str]:
    tok = lm.tokenizer
    tok.truncation_side = "left"  # keep the END of a long prompt: that is what GPT-2 continues from
    enc = _encode(tok, text)
    torch.manual_seed(seed)  # sampling is random; a fixed seed makes a request reproducible
    out = lm.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, top_p=0.92, temperature=0.8,
                            repetition_penalty=1.2, pad_token_id=tok.eos_token_id)
    new_tokens = out[0, enc["input_ids"].shape[1]:]
    continuation = tok.decode(new_tokens, skip_special_tokens=True)
    return {"output": continuation, "new_tokens": int(new_tokens.numel())}, continuation


# ---------------------------------------------------------------------------------------------
# T5: summarize
# ---------------------------------------------------------------------------------------------
def summarize(lm: LoadedModel, text: str, max_new_tokens: int) -> tuple[dict[str, Any], str]:
    tok = lm.tokenizer
    enc = _encode(tok, "summarize: " + text)
    out = lm.model.generate(**enc, max_new_tokens=max_new_tokens, min_new_tokens=min(8, max_new_tokens),
                            num_beams=2, no_repeat_ngram_size=3, early_stopping=True)
    summary = tok.decode(out[0], skip_special_tokens=True).strip()
    return {"output": summary, "input_tokens": int(enc["input_ids"].shape[1]),
            "input_truncated": bool(enc["input_ids"].shape[1] >= 512)}, summary
