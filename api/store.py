"""Where every inference is logged: Supabase Postgres in production, memory when running locally
without a DATABASE_URL.

What is stored (see db/migrations/001_trioformer.sql):
  inputs      one row per distinct prompt: an HMAC-SHA256 hash of the text, its length in
              characters and words, first/last seen and a counter. The raw text is NOT stored.
  inferences  one row per model call: which input (by id), model, task, output, server-side
              latency_ms, load_ms, cold_start, generation parameters, app version, served_at.
  benchmarks  materialized view: per model, per hour and all-time; median / p95 / mean latency.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import statistics
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol


def hash_input(text: str, pepper: str) -> str:
    """Keyed SHA-256 of the prompt. Same text -> same hash, so repeats can be counted,
    but the text cannot be read back, and without the secret pepper a guessed text cannot be
    confirmed by hashing it either."""
    return hmac.new(pepper.encode(), text.encode("utf-8"), hashlib.sha256).hexdigest()


@dataclass
class LogRecord:
    inference_id: int
    input_hash: str
    served_at: datetime


class Store(Protocol):
    backend: str

    def log(self, text: str, model_name: str, task: str, output: str, latency_ms: float, load_ms: float,
            cold_start: bool, params: dict[str, Any], app_version: str) -> LogRecord: ...

    def refresh_benchmarks(self) -> None: ...

    def benchmarks(self) -> list[dict[str, Any]]: ...

    def health(self) -> str: ...


class MemoryStore:
    """Same behaviour as the database, kept in a Python list. Used for local runs and tests."""

    backend = "memory"

    def __init__(self, pepper: str) -> None:
        self.pepper = pepper
        self.inputs: dict[str, dict[str, Any]] = {}
        self.inferences: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def log(self, text, model_name, task, output, latency_ms, load_ms, cold_start, params, app_version) -> LogRecord:
        h = hash_input(text, self.pepper)
        now = datetime.now(timezone.utc)
        with self._lock:
            row = self.inputs.setdefault(h, {"id": len(self.inputs) + 1, "input_hash": h, "char_count": len(text),
                                             "word_count": len(text.split()), "first_seen": now, "times_seen": 0})
            row["times_seen"] += 1
            row["last_seen"] = now
            rec = {"id": len(self.inferences) + 1, "input_id": row["id"], "model_name": model_name, "task": task,
                   "output": output, "latency_ms": latency_ms, "load_ms": load_ms, "cold_start": cold_start,
                   "params": params, "app_version": app_version, "served_at": now}
            self.inferences.append(rec)
        return LogRecord(rec["id"], h, now)

    def refresh_benchmarks(self) -> None:
        pass

    def benchmarks(self) -> list[dict[str, Any]]:
        groups: dict[tuple[str, str, datetime | None], list[dict[str, Any]]] = {}
        for r in self.inferences:
            hour = r["served_at"].replace(minute=0, second=0, microsecond=0)
            groups.setdefault((r["model_name"], "hour", hour), []).append(r)
            groups.setdefault((r["model_name"], "all_time", None), []).append(r)
        rows = []
        for (model, kind, bucket), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or datetime.min.replace(tzinfo=timezone.utc))):
            lat = sorted(r["latency_ms"] for r in rs)
            p95 = statistics.quantiles(lat, n=20, method="inclusive")[-1] if len(lat) > 1 else lat[0]
            rows.append({"model_name": model, "bucket_kind": kind, "bucket": bucket, "n_calls": len(rs),
                         "median_latency_ms": statistics.median(lat), "p95_latency_ms": p95,
                         "mean_latency_ms": statistics.fmean(lat), "cold_starts": sum(r["cold_start"] for r in rs),
                         "last_served_at": max(r["served_at"] for r in rs)})
        return rows

    def health(self) -> str:
        return "not_configured"


class PostgresStore:
    """Logs to Supabase Postgres through one reused connection (reconnects if it drops)."""

    backend = "supabase"

    def __init__(self, url: str, pepper: str) -> None:
        self.url = url
        self.pepper = pepper
        self._conn = None
        self._lock = threading.Lock()

    def _connection(self):
        import psycopg

        if self._conn is None or self._conn.closed:
            # prepare_threshold=None keeps this compatible with Supabase's connection pooler
            self._conn = psycopg.connect(self.url, autocommit=True, prepare_threshold=None, connect_timeout=10)
        return self._conn

    def _execute(self, fn):
        import psycopg

        with self._lock:
            for attempt in (1, 2):
                try:
                    return fn(self._connection())
                except psycopg.OperationalError:
                    self._conn = None  # stale connection (e.g. the pooler closed it): retry once
                    if attempt == 2:
                        raise

    def log(self, text, model_name, task, output, latency_ms, load_ms, cold_start, params, app_version) -> LogRecord:
        h = hash_input(text, self.pepper)

        def work(conn):
            with conn.transaction():
                input_id = conn.execute(
                    """insert into public.inputs (input_hash, char_count, word_count) values (%s, %s, %s)
                       on conflict (input_hash) do update
                         set times_seen = public.inputs.times_seen + 1, last_seen = now()
                       returning id""",
                    (h, len(text), len(text.split()))).fetchone()[0]
                inference_id, served_at = conn.execute(
                    """insert into public.inferences
                         (input_id, model_name, task, output, latency_ms, load_ms, cold_start, params, app_version)
                       values (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s) returning id, served_at""",
                    (input_id, model_name, task, output, latency_ms, load_ms, cold_start, json.dumps(params),
                     app_version)).fetchone()
            return LogRecord(inference_id, h, served_at)

        return self._execute(work)

    def refresh_benchmarks(self) -> None:
        self._execute(lambda conn: conn.execute("refresh materialized view public.benchmarks"))

    def benchmarks(self) -> list[dict[str, Any]]:
        def work(conn):
            cur = conn.execute("select * from public.benchmarks order by model_name, bucket_kind, bucket nulls first")
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

        return self._execute(work)

    def health(self) -> str:
        try:
            self._execute(lambda conn: conn.execute("select 1").fetchone())
            return "ok"
        except Exception:  # noqa: BLE001 - health check reports, never raises
            return "error"


def make_store(database_url: str | None, pepper: str) -> Store:
    return PostgresStore(database_url, pepper) if database_url else MemoryStore(pepper)
