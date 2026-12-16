"""Call every endpoint once and print what came back. Use it on your laptop or on Render:

    python -m scripts.smoke_test                                   (local, http://localhost:8000)
    python -m scripts.smoke_test https://trioformer-api.onrender.com

On Render's free tier the first call can take a minute while the service wakes up and loads a model.
It is also a quick way to put a few rows into Supabase before you look at /benchmarks.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request

TEXT = ("Transformers changed natural language processing by replacing recurrence with attention. "
        "Encoder models such as BERT read a whole sentence at once, decoder models such as GPT-2 write one "
        "token at a time, and encoder-decoder models such as T5 read first and then write. Engineering "
        "leaders need to know which one fits which job and what each one costs to run.")


def call(base: str, method: str, path: str, body: dict | None = None) -> tuple[int, dict, float]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, json.loads(r.read()), (time.perf_counter() - t0) * 1000
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), (time.perf_counter() - t0) * 1000


def main() -> None:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
    print(f"Testing {base}\n")
    ok = True
    for method, path, body, show in [
        ("GET", "/healthz", None, lambda b: f"database={b.get('database')} memory={b.get('memory_mb')} MB"),
        ("GET", "/version", None, lambda b: str(b.get("models"))),
        ("POST", "/encoder_attention", {"text": "the cat sat on the mat"},
         lambda b: f"{len(b['tokens'])}x{len(b['tokens'])} attention matrix, row 0 sums to {sum(b['attention'][0]):.3f}"),
        ("POST", "/bert_fillmask", {"text": TEXT},
         lambda b: f"hid '{b['masked_word']}', BERT says: " + ", ".join(p["token_str"] for p in b["predictions"])),
        ("POST", "/gpt2_continue", {"text": TEXT, "max_new_tokens": 30}, lambda b: "..." + b["output"][:160]),
        ("POST", "/t5_summarize", {"text": TEXT}, lambda b: b["output"][:200]),
        ("GET", "/benchmarks", None, lambda b: "; ".join(
            f"{r['model_name']}: n={r['n_calls']} median={r['median_latency_ms']:.0f} ms"
            for r in b["rows"] if r["bucket_kind"] == "all_time")),
    ]:
        status, b, waited = call(base, method, path, body)
        extra = f" server latency_ms={b['latency_ms']:.0f}" if "latency_ms" in b else ""
        if "cold_start" in b and b["cold_start"]:
            extra += f" (cold start: loading took {b['load_ms']:.0f} ms)"
        print(f"{method:4s} {path:20s} -> {status}  you waited {waited:.0f} ms{extra}")
        if status == 200:
            print(f"     {show(b)}")
        else:
            ok = False
            print(f"     ERROR: {b.get('detail', b)}")
    print("\nAll endpoints answered." if ok else "\nSome calls failed; see the ERROR lines above.")


if __name__ == "__main__":
    main()
