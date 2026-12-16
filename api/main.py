"""TrioFormer API: BERT, GPT-2 and T5 side by side, plus our hand-written encoder block.

Every model endpoint follows the same three steps:
  1. run the model and time it on the server (latency_ms),
  2. write the input hash, the output and the latency to Supabase (inputs + inferences),
  3. only then respond. If step 2 fails the caller gets HTTP 503 instead of an unlogged result.

Start locally:   double-click run_local.bat   (or: python -m uvicorn api.main:app --port 8000)
Interactive docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import os
import platform
from contextlib import asynccontextmanager
from typing import Any, Callable

from importlib.metadata import version as _pkg_version

import torch
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api import encoder_demo
from api.config import APP_VERSION, Settings, get_settings
from api.models import TASKS, InputError, ModelRegistry, RunResult, auto_mask, continue_text, fill_mask, summarize
from api.schemas import (BenchmarksOut, ContinueIn, ContinueOut, EncoderIn, EncoderOut, FillMaskIn, FillMaskOut,
                         SummarizeIn, SummarizeOut)
from api.store import Store, make_store

log = logging.getLogger("trioformer")

DESCRIPTION = """
Given a paragraph, TrioFormer runs the three transformer archetypes side by side:

* **BERT** (encoder-only) fills a masked word: `POST /bert_fillmask`
* **GPT-2** (decoder-only) continues the text: `POST /gpt2_continue`
* **T5** (encoder-decoder) summarizes it: `POST /t5_summarize`

plus `POST /encoder_attention`, which runs the team's hand-written encoder block (src/transformer.py)
and returns its attention heatmap. Every call is logged to Supabase **before** the response is sent:
a hash of the input (never the text), the output and the server-side `latency_ms`.
`GET /benchmarks` reads the aggregated latencies back from the `benchmarks` materialized view.
"""


def _memory_mb() -> float | None:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 2**20, 1)
    except Exception:  # noqa: BLE001
        return None


def create_app(settings: Settings | None = None, registry: ModelRegistry | None = None,
               store: Store | None = None) -> FastAPI:
    settings = settings or get_settings()
    registry = registry or ModelRegistry(settings)
    store = store or make_store(settings.database_url, settings.hash_pepper)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log.info("TrioFormer %s starting; logging to %s; models %s", APP_VERSION, store.backend, registry.model_ids)
        yield

    app = FastAPI(title="TrioFormer", version=APP_VERSION, description=DESCRIPTION, lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
                       allow_methods=["GET", "POST"], allow_headers=["*"])
    app.state.settings, app.state.registry, app.state.store = settings, registry, store

    def log_then_respond(text: str, model_name: str, task: str, log_output: str, result: RunResult,
                         params: dict[str, Any], background: BackgroundTasks) -> dict[str, Any]:
        """Write the inference to the store; only if that succeeds, build the response."""
        try:
            rec = store.log(text, model_name, task, log_output, result.latency_ms, result.load_ms,
                            result.cold_start, params, APP_VERSION)
        except Exception as exc:  # noqa: BLE001
            log.exception("logging failed")
            raise HTTPException(503, f"The model ran but the result could not be logged to the database, so it "
                                     f"is not returned (every result must be logged). Cause: {type(exc).__name__}.")
        background.add_task(_refresh_quietly)
        return {"model": model_name, "task": task, "latency_ms": round(result.latency_ms, 3),
                "load_ms": round(result.load_ms, 3), "cold_start": result.cold_start, "input_hash": rec.input_hash,
                "inference_id": rec.inference_id, "served_at": rec.served_at, "logged": True,
                "log_backend": store.backend, **result.payload}

    def _refresh_quietly() -> None:
        try:
            store.refresh_benchmarks()
        except Exception:  # noqa: BLE001 - the view is refreshed again on the next call
            log.warning("benchmarks refresh failed", exc_info=True)

    def run_model(key: str, fn: Callable) -> RunResult:
        try:
            return registry.run(key, fn)
        except InputError as exc:
            raise HTTPException(422, str(exc))
        except OSError as exc:  # model files could not be downloaded or read
            log.exception("model load failed")
            raise HTTPException(503, f"{registry.model_ids[key]} could not be loaded ({exc.__class__.__name__}). "
                                     "If the service just started, try again in a minute.")

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, Any]:
        return {"service": "TrioFormer", "version": APP_VERSION, "docs": "/docs",
                "endpoints": ["POST /encoder_attention", "POST /bert_fillmask", "POST /gpt2_continue",
                              "POST /t5_summarize", "GET /benchmarks", "GET /healthz", "GET /version"]}

    @app.get("/healthz", tags=["service"])
    def healthz() -> dict[str, Any]:
        """Liveness check. Fast: never loads a model. `database` is 'ok', 'not_configured' or 'error'."""
        return {"status": "ok", "version": APP_VERSION, "database": store.health(), "log_backend": store.backend,
                "models_loaded": registry.loaded(), "max_loaded_models": settings.max_loaded_models,
                "model_dtype": str(registry.dtype).replace("torch.", ""), "memory_mb": _memory_mb()}

    @app.get("/version", tags=["service"])
    def version() -> dict[str, Any]:
        """Code version, git commit (on Render) and the exact model checkpoints being served."""
        return {"version": APP_VERSION, "git_sha": settings.git_sha,
                "models": {"bert": settings.bert_model, "gpt2": settings.gpt2_model, "t5": settings.t5_model,
                           "encoder": encoder_demo.MODEL_NAME},
                "model_dtype": str(registry.dtype).replace("torch.", ""),
                "python": platform.python_version(), "torch": torch.__version__,
                "transformers": _pkg_version("transformers")}

    @app.post("/encoder_attention", response_model=EncoderOut, tags=["models"])
    def encoder_attention(body: EncoderIn, background: BackgroundTasks) -> dict[str, Any]:
        """Run the hand-written encoder block (src/transformer.py) on up to 16 tokens and return its attention.
        Toggle `use_positional_encoding` to see permutation-equivariance break."""
        try:
            with registry.lock:  # shares the lock so its seeding never disturbs a GPT-2 sampling seed
                out = encoder_demo.run(body.text, body.use_positional_encoding, body.seed)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        result = RunResult(out, "", out.pop("latency_ms"), 0.0, False)
        summary = f"{len(out['tokens'])} tokens, positional_encoding={body.use_positional_encoding}"
        return log_then_respond(body.text, encoder_demo.MODEL_NAME, "encoder-attention", summary, result,
                                {"use_positional_encoding": body.use_positional_encoding, "seed": body.seed},
                                background)

    @app.post("/bert_fillmask", response_model=FillMaskOut, tags=["models"])
    def bert_fillmask(body: FillMaskIn, background: BackgroundTasks) -> dict[str, Any]:
        """BERT (encoder-only) predicts the hidden word. Put `[MASK]` in the text, or leave `auto_mask` on and
        send any paragraph: one informative word in its first sentence is hidden for you."""
        masked_word: str | None = None

        def fn(lm):
            nonlocal masked_word
            text = body.text.replace("<mask>", lm.tokenizer.mask_token)
            if lm.tokenizer.mask_token not in text:
                if not body.auto_mask:
                    raise InputError("The text has no [MASK] token. Add one, or set auto_mask to true.")
                text, masked_word = auto_mask(text, lm.tokenizer.mask_token)
            payload, log_output = fill_mask(lm, text, body.top_k)
            payload["masked_text"] = text
            return payload, log_output

        result = run_model("bert", fn)
        result.payload["masked_word"] = masked_word
        return log_then_respond(body.text, registry.model_ids["bert"], TASKS["bert"], result.log_output, result,
                                {"top_k": body.top_k, "auto_mask": body.auto_mask}, background)

    @app.post("/gpt2_continue", response_model=ContinueOut, tags=["models"])
    def gpt2_continue(body: ContinueIn, background: BackgroundTasks) -> dict[str, Any]:
        """GPT-2 (decoder-only) writes what comes next, one token at a time (nucleus sampling, fixed seed)."""
        result = run_model("gpt2", lambda lm: continue_text(lm, body.text, body.max_new_tokens, body.seed))
        return log_then_respond(body.text, registry.model_ids["gpt2"], TASKS["gpt2"], result.log_output, result,
                                {"max_new_tokens": body.max_new_tokens, "seed": body.seed}, background)

    @app.post("/t5_summarize", response_model=SummarizeOut, tags=["models"])
    def t5_summarize(body: SummarizeIn, background: BackgroundTasks) -> dict[str, Any]:
        """T5 (encoder-decoder) reads the whole paragraph, then writes a summary (beam search, 2 beams)."""
        result = run_model("t5", lambda lm: summarize(lm, body.text, body.max_new_tokens))
        return log_then_respond(body.text, registry.model_ids["t5"], TASKS["t5"], result.log_output, result,
                                {"max_new_tokens": body.max_new_tokens}, background)

    @app.get("/benchmarks", response_model=BenchmarksOut, tags=["data"])
    def benchmarks() -> dict[str, Any]:
        """Latency per model, read from the Supabase `benchmarks` materialized view (refreshed first)."""
        try:
            store.refresh_benchmarks()
            rows = store.benchmarks()
        except Exception as exc:  # noqa: BLE001
            log.exception("benchmarks read failed")
            raise HTTPException(503, f"Could not read the benchmarks view ({type(exc).__name__}).")
        source = "supabase: public.benchmarks (materialized view)" if store.backend == "supabase" \
            else "in-memory log (no DATABASE_URL set)"
        return {"rows": rows, "source": source}

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
