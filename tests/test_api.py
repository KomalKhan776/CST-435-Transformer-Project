"""API tests: every endpoint, the response contract Product 5B depends on, input validation,
and the rule "log to the database before responding". Uses tiny offline models (tests/tiny_models.py)
and the in-memory store, so no internet or Supabase is needed."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app
from api.models import ModelRegistry, auto_mask
from api.store import MemoryStore, hash_input
from tests import tiny_models

TEXT = "The team wants a fast demo. Every model is logged and the latency numbers compare three architectures."


class FailingStore(MemoryStore):
    def log(self, *a, **k):
        raise ConnectionError("database down")


def make(max_loaded: int = 3, store=None):
    settings = Settings(max_loaded_models=max_loaded, hash_pepper="test-pepper", database_url=None)
    registry = ModelRegistry(settings, loader=tiny_models.loader)
    store = store or MemoryStore("test-pepper")
    return TestClient(create_app(settings, registry, store)), registry, store


@pytest.fixture()
def client():
    c, _, store = make()
    c.store = store
    return c


LOGGED_FIELDS = {"model", "task", "latency_ms", "load_ms", "cold_start", "input_hash", "inference_id", "served_at",
                 "logged", "log_backend"}


# service endpoints -----------------------------------------------------------------------------
def test_healthz_is_fast_and_loads_no_model(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["database"] == "not_configured" and body["models_loaded"] == []


def test_version_lists_models(client):
    body = client.get("/version").json()
    assert body["version"] and set(body["models"]) == {"bert", "gpt2", "t5", "encoder"}


def test_openapi_lists_every_required_endpoint(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p, method in [("/encoder_attention", "post"), ("/bert_fillmask", "post"), ("/gpt2_continue", "post"),
                      ("/t5_summarize", "post"), ("/benchmarks", "get"), ("/healthz", "get"), ("/version", "get")]:
        assert method in paths[p], p


# model endpoints ---------------------------------------------------------------------------------
def test_bert_fillmask_with_explicit_mask(client):
    r = client.post("/bert_fillmask", json={"text": "the cat sat on the [MASK] .", "top_k": 3})
    assert r.status_code == 200, r.text
    body = r.json()
    assert LOGGED_FIELDS <= body.keys()
    assert body["task"] == "fill-mask" and body["masked_word"] is None
    assert len(body["predictions"]) == 3
    assert all({"token_str", "score", "sequence"} <= p.keys() for p in body["predictions"])
    assert "[MASK]" not in body["predictions"][0]["sequence"]


def test_bert_fillmask_auto_masks_a_plain_paragraph(client):
    body = client.post("/bert_fillmask", json={"text": TEXT}).json()
    assert body["masked_word"] and "[MASK]" in body["masked_text"]


def test_bert_without_mask_and_auto_mask_off_is_422(client):
    assert client.post("/bert_fillmask", json={"text": TEXT, "auto_mask": False}).status_code == 422


def test_bert_two_masks_is_422(client):
    assert client.post("/bert_fillmask", json={"text": "[MASK] sat on the [MASK]"}).status_code == 422


def test_gpt2_continue_returns_only_the_continuation(client):
    r = client.post("/gpt2_continue", json={"text": TEXT, "max_new_tokens": 8})
    assert r.status_code == 200, r.text
    body = r.json()
    assert LOGGED_FIELDS <= body.keys() and body["task"] == "text-generation"
    assert isinstance(body["output"], str) and not body["output"].startswith(TEXT)
    assert 1 <= body["new_tokens"] <= 8


def test_gpt2_same_seed_same_output(client):
    a = client.post("/gpt2_continue", json={"text": TEXT, "max_new_tokens": 6, "seed": 7}).json()["output"]
    b = client.post("/gpt2_continue", json={"text": TEXT, "max_new_tokens": 6, "seed": 7}).json()["output"]
    assert a == b


def test_t5_summarize(client):
    r = client.post("/t5_summarize", json={"text": TEXT, "max_new_tokens": 10})
    assert r.status_code == 200, r.text
    body = r.json()
    assert LOGGED_FIELDS <= body.keys() and body["task"] == "summarization"
    assert isinstance(body["output"], str) and body["input_truncated"] is False


def test_encoder_attention_rows_sum_to_one_and_pe_toggle(client):
    on = client.post("/encoder_attention", json={"text": "the cat sat on the mat", "use_positional_encoding": True}).json()
    off = client.post("/encoder_attention", json={"text": "the cat sat on the mat", "use_positional_encoding": False}).json()
    assert on["tokens"] == ["the", "cat", "sat", "on", "the", "mat"]
    n = len(on["tokens"])
    assert len(on["attention"]) == n and all(len(row) == n for row in on["attention"])
    assert len(on["heads"]) == on["config"]["n_heads"]
    for row in on["attention"]:
        assert sum(row) == pytest.approx(1.0, abs=1e-5)
    # without positional encoding the two "the" tokens (positions 0 and 4) attend identically
    assert off["attention"][0] == pytest.approx(off["attention"][4], abs=1e-6)
    assert on["attention"][0] != pytest.approx(on["attention"][4], abs=1e-6)
    assert on["model"] == "handwritten-encoder"


# validation ------------------------------------------------------------------------------------
@pytest.mark.parametrize("path", ["/bert_fillmask", "/gpt2_continue", "/t5_summarize"])
@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "   "}, {"text": "x" * 4001}])
def test_bad_text_is_422(client, path, payload):
    r = client.post(path, json=payload)
    assert r.status_code == 422 and "detail" in r.json()


def test_out_of_range_parameters_are_422(client):
    assert client.post("/gpt2_continue", json={"text": TEXT, "max_new_tokens": 1000}).status_code == 422
    assert client.post("/bert_fillmask", json={"text": TEXT, "top_k": 50}).status_code == 422


# logging -----------------------------------------------------------------------------------------
def test_every_call_is_logged_before_the_response(client):
    body = client.post("/t5_summarize", json={"text": TEXT, "max_new_tokens": 10}).json()
    rows = [r for r in client.store.inferences if r["id"] == body["inference_id"]]
    assert len(rows) == 1
    row = rows[0]
    assert row["model_name"] == body["model"] and row["output"] == body["output"]
    assert row["latency_ms"] == pytest.approx(body["latency_ms"], abs=1e-3)


def test_raw_text_is_never_stored_only_its_hash(client):
    client.post("/gpt2_continue", json={"text": TEXT, "max_new_tokens": 5})
    client.post("/bert_fillmask", json={"text": TEXT})
    stored = repr(client.store.inputs) + repr(client.store.inferences)
    assert TEXT not in stored and "latency numbers compare" not in stored
    h = hash_input(TEXT, "test-pepper")
    assert h in client.store.inputs and client.store.inputs[h]["times_seen"] == 2
    assert hash_input(TEXT, "other-pepper") != h  # the pepper matters


def test_if_logging_fails_no_result_is_returned():
    c, _, _ = make(store=FailingStore("p"))
    r = c.post("/gpt2_continue", json={"text": TEXT, "max_new_tokens": 5})
    assert r.status_code == 503
    assert "output" not in r.json() and "logged" in r.json()["detail"]


def test_benchmarks_aggregate_by_model(client):
    for _ in range(3):
        client.post("/gpt2_continue", json={"text": TEXT, "max_new_tokens": 3})
    client.post("/bert_fillmask", json={"text": TEXT})
    rows = client.get("/benchmarks").json()["rows"]
    all_time = {r["model_name"]: r for r in rows if r["bucket_kind"] == "all_time"}
    assert all_time["distilbert/distilgpt2"]["n_calls"] == 3
    assert all_time["distilbert/distilbert-base-uncased"]["n_calls"] == 1
    hourly = [r for r in rows if r["bucket_kind"] == "hour"]
    assert hourly and all(r["bucket"] is not None for r in hourly)
    for r in rows:
        assert r["median_latency_ms"] <= r["p95_latency_ms"] + 1e-9


# lazy loading and the memory limit ------------------------------------------------------------------
def test_models_load_lazily_and_report_cold_start():
    c, registry, _ = make()
    assert registry.loaded() == []
    first = c.post("/t5_summarize", json={"text": TEXT, "max_new_tokens": 8}).json()
    second = c.post("/t5_summarize", json={"text": TEXT, "max_new_tokens": 8}).json()
    assert first["cold_start"] is True and first["load_ms"] > 0
    assert second["cold_start"] is False and second["load_ms"] == 0
    assert registry.loaded() == ["google-t5/t5-small"]


def test_max_loaded_models_evicts_least_recently_used():
    c, registry, _ = make(max_loaded=1)
    c.post("/bert_fillmask", json={"text": TEXT})
    c.post("/gpt2_continue", json={"text": TEXT, "max_new_tokens": 3})
    assert registry.loaded() == ["distilbert/distilgpt2"]
    again = c.post("/bert_fillmask", json={"text": TEXT}).json()
    assert again["cold_start"] is True


# helper -----------------------------------------------------------------------------------------
def test_auto_mask_picks_longest_content_word_in_first_sentence():
    masked, word = auto_mask("The transformer is fast. Extraordinarily long words later are ignored.", "[MASK]")
    assert word == "transformer" and masked.startswith("The [MASK] is fast.")
    assert auto_mask("a [MASK] b", "[MASK]") == ("a [MASK] b", None)
