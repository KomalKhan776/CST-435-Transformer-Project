"""Stress the memory limit: call BERT -> GPT-2 -> T5 in a loop (every call switches model, the worst case
for MAX_LOADED_MODELS=1) and record memory after each call. Prints a Markdown table.

    python -m scripts.memory_check http://localhost:8000 --rounds 5

Used by .github/workflows/memory-check.yml, which runs the API in a container limited to 512 MB and 0.1 CPU,
like Render's free tier. Exits with an error if any call fails.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

TEXT = ("Transformers replaced recurrence with attention. Encoder models read a whole sentence at once, decoder "
        "models write one token at a time, and encoder-decoder models read first and then write. Leaders need to know "
        "which one fits which job and what each one costs to run on modest hardware.")
CALLS = [("/bert_fillmask", {"text": TEXT}), ("/gpt2_continue", {"text": TEXT, "max_new_tokens": 40}),
         ("/t5_summarize", {"text": TEXT})]


def request(url: str, body: dict | None = None, timeout: int = 300) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {"detail": e.read().decode(errors="replace")[:200]}
    except Exception as e:  # noqa: BLE001 - connection reset = the process was probably killed
        return 0, {"detail": f"{type(e).__name__}: {e}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", nargs="?", default="http://localhost:8000")
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    base = args.base.rstrip("/")
    _, h = request(base + "/healthz")
    print(f"Idle memory before any model: {h.get('memory_mb')} MB (max_loaded_models={h.get('max_loaded_models')}, "
          f"dtype={h.get('model_dtype')})\n")
    print("| round | endpoint | status | latency_ms | cold start | load_ms | memory after (MB) |")
    print("|---:|---|---:|---:|---|---:|---:|")
    failures, peak = 0, 0.0
    for rnd in range(1, args.rounds + 1):
        for path, body in CALLS:
            status, b = request(base + path, body)
            _, h = request(base + "/healthz", timeout=60)
            mem = h.get("memory_mb") or 0.0
            peak = max(peak, mem)
            if status != 200:
                failures += 1
            print(f"| {rnd} | {path} | {status} | {b.get('latency_ms', 0):.0f} | {b.get('cold_start', '')} | "
                  f"{b.get('load_ms', 0):.0f} | {mem} |" + ("" if status == 200 else f" ERROR {b.get('detail')}"))
            sys.stdout.flush()
    print(f"\n{args.rounds * len(CALLS)} calls, {failures} failed, highest process memory {peak} MB.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
