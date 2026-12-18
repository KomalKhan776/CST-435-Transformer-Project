"""A tiny stand-in for the TrioFormer API and the Supabase REST view, used ONLY by tests.

It returns canned replies in the agreed contract so the interface can be tested
without Render or Supabase. It is never imported by the Streamlit app.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKENS = ["the", "cat", "sat"]
ATT = [[0.5, 0.25, 0.25], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]]
BENCH = [
    {"model_name": "distilbert/distilbert-base-uncased", "bucket_kind": "hour", "bucket": "2026-12-14T08:00:00+00:00",
     "n_calls": 3, "cold_starts": 1, "median_latency_ms": 41.0, "p95_latency_ms": 60.0, "mean_latency_ms": 45.0, "last_served_at": None},
    {"model_name": "distilbert/distilgpt2", "bucket_kind": "hour", "bucket": "2026-12-14T08:00:00+00:00",
     "n_calls": 3, "cold_starts": 1, "median_latency_ms": 310.0, "p95_latency_ms": 400.0, "mean_latency_ms": 320.0, "last_served_at": None},
    {"model_name": "distilbert/distilgpt2", "bucket_kind": "all_time", "bucket": None,
     "n_calls": 3, "cold_starts": 1, "median_latency_ms": 310.0, "p95_latency_ms": 400.0, "mean_latency_ms": 320.0, "last_served_at": None},
]


class Handler(BaseHTTPRequestHandler):
    mode = "ok"  # "ok" or "down" (503 for everything)

    def log_message(self, *args):  # keep test output quiet
        pass

    def _send(self, code: int, body) -> None:
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if Handler.mode == "down":
            return self._send(503, {"detail": "Service waking up"})
        if self.path == "/healthz":
            return self._send(200, {"status": "ok", "database": "ok", "models_loaded": []})
        if self.path == "/version":
            return self._send(200, {"version": "test", "git_sha": "abc", "models": {}})
        if self.path == "/benchmarks":
            return self._send(200, {"rows": BENCH})
        if self.path.startswith("/rest/v1/benchmarks"):
            if self.headers.get("apikey") is None:
                return self._send(401, {"message": "no key"})
            return self._send(200, BENCH)
        return self._send(404, {"detail": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        if Handler.mode == "down":
            return self._send(503, {"detail": "Service waking up"})
        common = {"latency_ms": 12.5, "logged": True, "cold_start": False, "load_ms": 0, "inference_id": 1}
        if self.path == "/encoder_attention":
            return self._send(200, {"tokens": TOKENS, "attention": ATT,
                                    "use_positional_encoding": body.get("use_positional_encoding"), **common})
        if self.path == "/bert_fillmask":
            return self._send(200, {"model": "distilbert/distilbert-base-uncased", "predictions": [
                {"token_str": "reading", "score": 0.4, "sequence": "x"},
                {"token_str": "labelling", "score": 0.2, "sequence": "y"}], **common})
        if self.path == "/gpt2_continue":
            return self._send(200, {"model": "distilbert/distilgpt2", "output": " learns patterns.", **common})
        if self.path == "/t5_summarize":
            return self._send(200, {"model": "google-t5/t5-small", "output": "Pick the right model.", **common})
        return self._send(404, {"detail": "not found"})


def start(port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"
