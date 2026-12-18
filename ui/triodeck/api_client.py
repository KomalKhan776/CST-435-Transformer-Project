"""HTTPS client for the team's TrioFormer FastAPI service on Render.

Every call returns an ApiResult that carries BOTH latencies:
* server_latency_ms: the latency_ms the FastAPI service measured and logged to Supabase;
* e2e_ms: how long this app waited, from sending the request to having the parsed reply.
The two are never substituted for each other. If the service fails, ok is False,
data is None and error explains what happened. Nothing is cached or invented.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import requests


@dataclass
class ApiResult:
    ok: bool
    endpoint: str
    e2e_ms: float
    requested_at: str
    data: Any = None
    status_code: int | None = None
    error: str | None = None
    likely_cold_start: bool = False
    server_latency_ms: float | None = field(default=None)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _server_latency(data: Any) -> float | None:
    """Pull the server-side latency out of a response, accepting a few common key names."""
    if not isinstance(data, dict):
        return None
    for key in ("latency_ms", "server_latency_ms", "elapsed_ms"):
        value = data.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


class TrioFormerClient:
    """Thin client: one method per FastAPI endpoint, no model code."""

    def __init__(self, base_url: str, timeout_s: float = 120.0, session: requests.Session | None = None):
        self.base_url = base_url.rstrip("/")
        # (connect timeout, read timeout). Render's free tier can take ~1 minute to wake up.
        self.timeout = (10.0, timeout_s)
        self.session = session or requests.Session()

    def _call(self, method: str, path: str, payload: dict[str, Any] | None = None) -> ApiResult:
        url = f"{self.base_url}{path}"
        requested_at = _now_iso()
        start = time.perf_counter()
        try:
            resp = self.session.request(method, url, json=payload, timeout=self.timeout)
            e2e_ms = (time.perf_counter() - start) * 1000
        except requests.Timeout:
            e2e_ms = (time.perf_counter() - start) * 1000
            return ApiResult(False, path, e2e_ms, requested_at, error=(
                f"No reply within {self.timeout[1]:.0f} s. The Render service may be cold-starting; "
                "wait a minute and try again."), likely_cold_start=True)
        except requests.ConnectionError as exc:
            e2e_ms = (time.perf_counter() - start) * 1000
            return ApiResult(False, path, e2e_ms, requested_at, error=(
                f"Could not reach {self.base_url}. The service may be asleep or the URL is wrong. ({exc.__class__.__name__})"),
                likely_cold_start=True)
        except requests.RequestException as exc:
            e2e_ms = (time.perf_counter() - start) * 1000
            return ApiResult(False, path, e2e_ms, requested_at, error=f"Request failed: {exc}")

        try:
            data = resp.json()
        except ValueError:
            data = None

        if not resp.ok:
            detail = data.get("detail") if isinstance(data, dict) else None
            text = detail if detail else (resp.text[:300] if resp.text else resp.reason)
            cold = resp.status_code in (502, 503, 504)
            hint = " Render returns this while the service is waking up; retry in a minute." if cold else ""
            return ApiResult(False, path, e2e_ms, requested_at, status_code=resp.status_code,
                             error=f"HTTP {resp.status_code}: {text}.{hint}", likely_cold_start=cold)
        if data is None:
            return ApiResult(False, path, e2e_ms, requested_at, status_code=resp.status_code,
                             error="The service replied, but not with JSON.")
        return ApiResult(True, path, e2e_ms, requested_at, data=data, status_code=resp.status_code,
                         server_latency_ms=_server_latency(data))

    # --- one method per endpoint -------------------------------------------------
    def healthz(self) -> ApiResult:
        return self._call("GET", "/healthz")

    def version(self) -> ApiResult:
        return self._call("GET", "/version")

    def benchmarks(self) -> ApiResult:
        return self._call("GET", "/benchmarks")

    def encoder_attention(self, text: str, use_positional_encoding: bool) -> ApiResult:
        return self._call("POST", "/encoder_attention",
                          {"text": text, "use_positional_encoding": use_positional_encoding})

    def bert_fillmask(self, text: str, top_k: int = 5) -> ApiResult:
        return self._call("POST", "/bert_fillmask", {"text": text, "top_k": top_k})

    def gpt2_continue(self, text: str, max_new_tokens: int = 40) -> ApiResult:
        return self._call("POST", "/gpt2_continue", {"text": text, "max_new_tokens": max_new_tokens})

    def t5_summarize(self, text: str, max_new_tokens: int = 60) -> ApiResult:
        return self._call("POST", "/t5_summarize", {"text": text, "max_new_tokens": max_new_tokens})


# --- helpers that read model outputs without assuming one exact schema --------------
def text_output(data: Any) -> str | None:
    """Return the generated text from a GPT-2 or T5 response."""
    if not isinstance(data, dict):
        return None
    for key in ("output", "summary", "continuation", "generated_text", "text", "result"):
        value = data.get(key)
        if isinstance(value, str):
            return value
    return None


def fillmask_predictions(data: Any) -> list[dict[str, Any]]:
    """Return BERT predictions as a list of {token_str, score, sequence} dicts."""
    if isinstance(data, list):
        preds = data
    elif isinstance(data, dict):
        preds = data.get("predictions") or data.get("output") or data.get("results") or []
    else:
        preds = []
    rows = []
    for p in preds if isinstance(preds, list) else []:
        if isinstance(p, dict):
            rows.append({
                "token": p.get("token_str", p.get("token")),
                "score": p.get("score"),
                "sequence": p.get("sequence"),
            })
    return rows


def attention_matrix(data: Any) -> tuple[list[str], list[list[float]]] | None:
    """Return (tokens, seq x seq attention) from /encoder_attention, averaging heads if needed."""
    if not isinstance(data, dict):
        return None
    matrix = data.get("attention") or data.get("attention_weights") or data.get("heatmap")
    if matrix is None and isinstance(data.get("heads"), list) and data["heads"]:
        matrix = data["heads"]
    if not isinstance(matrix, list) or not matrix:
        return None
    # Head-stacked [heads][seq][seq] -> average over heads.
    if isinstance(matrix[0], list) and matrix[0] and isinstance(matrix[0][0], list):
        n_heads = len(matrix)
        matrix = [[sum(matrix[h][i][j] for h in range(n_heads)) / n_heads
                   for j in range(len(matrix[0][i]))] for i in range(len(matrix[0]))]
    tokens = data.get("tokens")
    if not isinstance(tokens, list) or len(tokens) != len(matrix):
        tokens = [f"t{i}" for i in range(len(matrix))]
    return [str(t) for t in tokens], matrix
