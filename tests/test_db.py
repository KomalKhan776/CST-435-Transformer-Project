"""Database tests against a real Postgres (CI starts one; locally they run only if TEST_DATABASE_URL is set).

Checks the migration applies (twice), that logging writes inputs + inferences with a hash and not the
text, that the benchmarks view aggregates by model, and that the public `anon` role can read the view
but not the raw tables. Never point TEST_DATABASE_URL at your real Supabase project: it deletes rows.
"""
from __future__ import annotations

import os

import pytest

URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set (CI sets it)")

TEXT = "A paragraph that must never be stored in plain text."


@pytest.fixture()
def conn():
    import psycopg

    from db.migrate import migrate

    migrate(URL)
    migrate(URL)  # idempotent
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("truncate public.inferences, public.inputs restart identity cascade")
        c.execute("do $$ begin if not exists (select from pg_roles where rolname='anon') then "
                  "create role anon nologin; end if; end $$")
        migrate(URL)  # re-run so the grants for anon apply
        yield c


def test_log_refresh_and_read(conn):
    from api.store import PostgresStore, hash_input

    store = PostgresStore(URL, "pepper")
    assert store.health() == "ok"
    for ms in (10.0, 20.0, 30.0):
        store.log(TEXT, "distilbert/distilgpt2", "text-generation", "and then", ms, 0.0, False, {"seed": 1}, "t")
    rec = store.log(TEXT, "google-t5/t5-small", "summarization", "short", 50.0, 900.0, True, {}, "t")
    assert rec.input_hash == hash_input(TEXT, "pepper") and rec.inference_id > 0

    inputs = conn.execute("select input_hash, times_seen, char_count from public.inputs").fetchall()
    assert inputs == [(rec.input_hash, 4, len(TEXT))]
    dump = str(conn.execute("select * from public.inputs").fetchall()) + \
        str(conn.execute("select * from public.inferences").fetchall())
    assert TEXT not in dump

    store.refresh_benchmarks()
    rows = {(r["model_name"], r["bucket_kind"]): r for r in store.benchmarks()}
    gpt = rows[("distilbert/distilgpt2", "all_time")]
    assert gpt["n_calls"] == 3 and gpt["median_latency_ms"] == pytest.approx(20.0)
    assert gpt["bucket"] is None
    assert rows[("distilbert/distilgpt2", "hour")]["bucket"] is not None
    assert rows[("google-t5/t5-small", "all_time")]["cold_starts"] == 1


def test_anon_can_read_the_view_but_not_the_raw_tables(conn):
    import psycopg

    conn.execute("refresh materialized view public.benchmarks")
    conn.execute("set role anon")
    try:
        conn.execute("select count(*) from public.benchmarks").fetchone()
        for table in ("public.inferences", "public.inputs"):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(f"select * from {table}")
    finally:
        conn.execute("reset role")


def test_bad_rows_are_rejected(conn):
    import psycopg

    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("insert into public.inputs (input_hash, char_count, word_count) values ('not-a-hash', 1, 1)")


def test_full_api_logs_to_postgres_before_responding(conn):
    from fastapi.testclient import TestClient

    from api.config import Settings
    from api.main import create_app
    from api.models import ModelRegistry
    from api.store import PostgresStore
    from tests import tiny_models

    settings = Settings(database_url=URL, hash_pepper="pepper")
    client = TestClient(create_app(settings, ModelRegistry(settings, loader=tiny_models.loader),
                                   PostgresStore(URL, "pepper")))
    assert client.get("/healthz").json()["database"] == "ok"
    body = client.post("/gpt2_continue", json={"text": TEXT, "max_new_tokens": 4}).json()
    row = conn.execute("select model_name, output, latency_ms from public.inferences where id = %s",
                       (body["inference_id"],)).fetchone()
    assert row[0] == body["model"] and row[1] == body["output"]
    assert row[2] == pytest.approx(body["latency_ms"], abs=1e-2)
    client.post("/encoder_attention", json={"text": "the cat sat"})
    bench = client.get("/benchmarks").json()
    assert bench["source"].startswith("supabase")
    assert {r["model_name"] for r in bench["rows"]} == {"distilbert/distilgpt2", "handwritten-encoder"}
