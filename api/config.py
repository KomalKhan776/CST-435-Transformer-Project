"""Settings, read once from environment variables (Render dashboard, or .env when running locally)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

APP_VERSION = "1.0.0"


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # The three pretrained checkpoints. The small "distilled" versions keep the service inside
    # Render's free 512 MB; set these to bert-base-uncased / gpt2 / t5-base on a bigger machine.
    bert_model: str = field(default_factory=lambda: os.getenv("BERT_MODEL", "distilbert/distilbert-base-uncased"))
    gpt2_model: str = field(default_factory=lambda: os.getenv("GPT2_MODEL", "distilbert/distilgpt2"))
    t5_model: str = field(default_factory=lambda: os.getenv("T5_MODEL", "google-t5/t5-small"))
    # How many of the three models may sit in memory at once. Render free tier: 1 (the others are
    # unloaded and re-read from disk when called, which shows up as cold_start/load_ms).
    max_loaded_models: int = field(default_factory=lambda: max(1, _int("MAX_LOADED_MODELS", 3)))
    # float32 (exact, default) or bfloat16 (half the memory; used on Render's free tier)
    model_dtype: str = field(default_factory=lambda: os.getenv("MODEL_DTYPE", "float32"))
    torch_threads: int = field(default_factory=lambda: _int("TORCH_THREADS", 0))  # 0 = PyTorch default
    database_url: str | None = field(default_factory=lambda: os.getenv("DATABASE_URL") or None)
    hash_pepper: str = field(default_factory=lambda: os.getenv("HASH_PEPPER", "local-dev-pepper"))
    max_input_chars: int = field(default_factory=lambda: _int("MAX_INPUT_CHARS", 4000))
    git_sha: str | None = field(default_factory=lambda: os.getenv("RENDER_GIT_COMMIT") or os.getenv("GIT_SHA"))


def get_settings() -> Settings:
    return Settings()
