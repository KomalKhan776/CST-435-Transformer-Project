"""Read-only access to the team's Supabase `benchmarks` materialized view.

This uses Supabase's REST endpoint (PostgREST) with the anon key and only ever
issues HTTP GET. There is no insert, update, delete, upsert or RPC call here.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

MODEL_COLS = ("model_name", "model")
TIME_COLS = ("bucket", "bucket_start", "day", "hour", "period", "served_day", "served_at")
MEDIAN_COLS = ("median_latency_ms", "p50_latency_ms", "median_ms", "p50_ms")


@dataclass
class BenchmarksResult:
    ok: bool
    frame: pd.DataFrame | None
    e2e_ms: float
    error: str | None = None


def fetch_benchmarks(supabase_url: str, anon_key: str, view: str = "benchmarks",
                     timeout_s: float = 20.0) -> BenchmarksResult:
    """GET every row of the benchmarks view with the anon key."""
    url = f"{supabase_url.rstrip('/')}/rest/v1/{view}"
    headers = {"apikey": anon_key, "Authorization": f"Bearer {anon_key}", "Accept": "application/json"}
    start = time.perf_counter()
    try:
        resp = requests.get(url, headers=headers, params={"select": "*"}, timeout=timeout_s)
    except requests.RequestException as exc:
        return BenchmarksResult(False, None, (time.perf_counter() - start) * 1000,
                                f"Could not reach Supabase: {exc.__class__.__name__}")
    e2e_ms = (time.perf_counter() - start) * 1000
    if not resp.ok:
        hint = ""
        if resp.status_code in (401, 403):
            hint = " The anon role probably lacks SELECT on the view (GRANT SELECT ON public.benchmarks TO anon)."
        elif resp.status_code == 404:
            hint = f" No view named '{view}' is exposed in the public schema."
        return BenchmarksResult(False, None, e2e_ms, f"HTTP {resp.status_code}: {resp.text[:200]}.{hint}")
    try:
        rows = resp.json()
    except ValueError:
        return BenchmarksResult(False, None, e2e_ms, "Supabase did not return JSON.")
    return BenchmarksResult(True, pd.DataFrame(rows), e2e_ms)


def _pick(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    return next((c for c in names if c in frame.columns), None)


def tidy(frame: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Normalise column names to model / bucket / median_latency_ms.

    Returns (frame, note). `bucket` is absent when the view has no time column.
    """
    model_col = _pick(frame, MODEL_COLS)
    median_col = _pick(frame, MEDIAN_COLS)
    if model_col is None or median_col is None:
        return frame, ("The view has no recognisable model / median latency columns. "
                       f"Columns found: {', '.join(map(str, frame.columns))}")
    out = frame.rename(columns={model_col: "model", median_col: "median_latency_ms"}).copy()
    out["median_latency_ms"] = pd.to_numeric(out["median_latency_ms"], errors="coerce")
    if "bucket_kind" in out.columns:
        # TrioFormer's view stores both hourly rows and one 'all_time' row per model.
        out = out[out["bucket_kind"] == "hour"]
    time_col = _pick(frame, TIME_COLS)
    note = None
    if time_col is not None:
        out = out.rename(columns={time_col: "bucket"})
        out["bucket"] = pd.to_datetime(out["bucket"], utc=True, errors="coerce")
        out = out.dropna(subset=["bucket"]).sort_values(["bucket", "model"])
    else:
        note = ("The view aggregates by model only (no time column), so it can show the current "
                "median but not a history. Ask the team to add a time bucket to the view.")
    return out, note


def all_time_summary(frame: pd.DataFrame) -> pd.DataFrame | None:
    """Return the 'all_time' rows (one per model) if the view provides them."""
    if "bucket_kind" not in frame.columns:
        return None
    rows = frame[frame["bucket_kind"] == "all_time"].drop(columns=["bucket_kind", "bucket"], errors="ignore")
    return rows.reset_index(drop=True) if not rows.empty else None


def rows_from_api(data: object) -> list[dict]:
    """GET /benchmarks on FastAPI returns {"rows": [...]}; accept a bare list too."""
    if isinstance(data, dict):
        data = data.get("rows", [])
    return [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []
