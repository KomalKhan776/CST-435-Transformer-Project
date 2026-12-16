"""Request and response models. These are the API contract that the Product 5B Streamlit app relies on;
docs/API.md describes the same thing in plain words. Change them only together with that file."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

MAX_CHARS = 4000
EXAMPLE = ("The learning and development team wants a single hosted demo that compares three transformer "
           "architectures. Engineering leadership will use the latency numbers to decide which model fits "
           "which job, so every comparison is logged to a database.")


class TextIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS, description="The paragraph to process.",
                      examples=[EXAMPLE])

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text is empty")
        return v


class FillMaskIn(TextIn):
    top_k: int = Field(5, ge=1, le=10, description="How many candidate tokens to return.")
    auto_mask: bool = Field(True, description="If the text has no [MASK], hide one word automatically.")


class ContinueIn(TextIn):
    max_new_tokens: int = Field(40, ge=1, le=100)
    seed: int = Field(42, ge=0, le=2**31 - 1, description="Sampling seed; same seed + text = same output.")


class SummarizeIn(TextIn):
    max_new_tokens: int = Field(60, ge=8, le=150)


class EncoderIn(BaseModel):
    text: str = Field("the cat sat on the mat because the cat was tired", min_length=1, max_length=200)
    use_positional_encoding: bool = True
    seed: int = Field(0, ge=0, le=2**31 - 1)


class Logged(BaseModel):
    """Fields every logged endpoint returns."""
    model: str = Field(..., description="Hugging Face model id (or 'handwritten-encoder').")
    task: str
    latency_ms: float = Field(..., description="Server-side inference time in ms. Excludes model loading and network.")
    load_ms: float = Field(..., description="Time spent loading the model for this request (0 when it was already loaded).")
    cold_start: bool
    input_hash: str = Field(..., description="HMAC-SHA256 of the input text; the text itself is not stored.")
    inference_id: int
    served_at: datetime
    logged: bool = True
    log_backend: str = Field(..., description="'supabase' in production, 'memory' when run without a database.")


class Prediction(BaseModel):
    token_str: str
    score: float
    sequence: str


class FillMaskOut(Logged):
    predictions: list[Prediction]
    masked_text: str = Field(..., description="The text BERT actually saw, with [MASK] in it.")
    masked_word: Optional[str] = Field(None, description="The word auto_mask hid (null if you supplied [MASK]).")


class ContinueOut(Logged):
    output: str = Field(..., description="The continuation only; the prompt is not repeated.")
    new_tokens: int


class SummarizeOut(Logged):
    output: str
    input_tokens: int
    input_truncated: bool = Field(..., description="True if the text was cut at T5's 512-token limit.")


class EncoderOut(Logged):
    tokens: list[str]
    attention: list[list[float]] = Field(..., description="Head-averaged attention matrix, tokens x tokens. Rows sum to 1.")
    heads: list[list[list[float]]] = Field(..., description="One tokens x tokens matrix per head.")
    use_positional_encoding: bool
    config: dict[str, Any]


class BenchmarksOut(BaseModel):
    rows: list[dict[str, Any]]
    source: str
    note: str = ("bucket_kind='hour' rows give one point per model per hour (bucket = start of the hour, UTC); "
                 "bucket_kind='all_time' rows (bucket = null) summarise everything. Latencies are server-side ms.")
