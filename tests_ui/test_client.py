import fake_trioformer
import pytest

from triodeck.api_client import TrioFormerClient, attention_matrix, fillmask_predictions, text_output
from triodeck.benchmarks import all_time_summary, fetch_benchmarks, rows_from_api, tidy


@pytest.fixture()
def server():
    fake_trioformer.Handler.mode = "ok"
    srv, url = fake_trioformer.start()
    yield url
    srv.shutdown()


def test_every_endpoint_reports_both_latencies(server):
    c = TrioFormerClient(server)
    for r in (c.encoder_attention("the cat sat", True), c.bert_fillmask("a [MASK]"),
              c.gpt2_continue("hi"), c.t5_summarize("long text")):
        assert r.ok, r.error
        assert r.server_latency_ms == 12.5
        assert r.e2e_ms > 0
    assert c.healthz().ok and c.version().ok and c.benchmarks().ok


def test_parsers(server):
    c = TrioFormerClient(server)
    tokens, m = attention_matrix(c.encoder_attention("the cat sat", False).data)
    assert tokens == ["the", "cat", "sat"] and all(abs(sum(r) - 1) < 1e-9 for r in m)
    assert fillmask_predictions(c.bert_fillmask("a [MASK]").data)[0]["token"] == "reading"
    assert text_output(c.t5_summarize("x").data) == "Pick the right model."


def test_head_stacked_attention_is_averaged():
    data = {"heads": [[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]], "tokens": ["a", "b"]}
    assert attention_matrix(data)[1] == [[0.5, 0.5], [0.5, 0.5]]


def test_cold_start_503_fails_honestly(server):
    fake_trioformer.Handler.mode = "down"
    r = TrioFormerClient(server).gpt2_continue("hi")
    assert not r.ok and r.data is None and r.likely_cold_start and "503" in r.error


def test_unreachable_service_fails_honestly():
    r = TrioFormerClient("http://127.0.0.1:9", timeout_s=2).t5_summarize("x")
    assert not r.ok and r.data is None and r.error


def test_benchmarks_view_read(server):
    res = fetch_benchmarks(server, "sb_publishable_x")
    assert res.ok
    frame, note = tidy(res.frame)
    assert note is None and set(frame["model"]) == {"distilbert/distilbert-base-uncased", "distilbert/distilgpt2"}
    assert len(frame) == 2  # the all_time row is excluded from the time series
    assert len(all_time_summary(res.frame)) == 1
    assert len(rows_from_api({"rows": [{"a": 1}]})) == 1
