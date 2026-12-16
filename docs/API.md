# TrioFormer API contract (for Product 5B "TrioDeck" and any classmate's interface)

Base URL: your Render service, e.g. `https://trioformer-api.onrender.com`. Interactive docs: `<base>/docs`.
All request and response bodies are JSON. This contract is versioned by `GET /version` (`version` = 1.0.0); fields
are only ever added, never renamed or removed, within 1.x.

## Behaviour every client should expect

* **Cold starts.** Render's free tier sleeps after 15 minutes without traffic; the first request then waits about
  a minute. A model that is not in memory is loaded first: the response says `cold_start: true` and `load_ms`.
  Use a client timeout of at least 120 seconds and show the user that the service is waking up.
* **`latency_ms` is server-side inference time only** (tokenize + model + decode). It excludes model loading,
  logging and the network. The time your browser waits is always larger; measure it yourself and label it separately.
* **Errors** always look like `{"detail": "..."}` (422 validation errors have a list in `detail`).
  `422` = bad input (empty text, over 4,000 characters, parameter out of range, two `[MASK]` tokens).
  `503` = the model could not be loaded, or the result could not be logged (results are never returned unlogged).
  There is no caching: every 200 response is a fresh model run that has been written to the database.
* **One request at a time** runs on the model; concurrent requests queue.

## Common fields in every model response

| Field | Type | Meaning |
|---|---|---|
| `model` | str | Hugging Face id, e.g. `distilbert/distilgpt2`, or `handwritten-encoder` |
| `task` | str | `fill-mask`, `text-generation`, `summarization` or `encoder-attention` |
| `latency_ms` | float | server-side inference time (see above) |
| `load_ms` | float | time spent loading the model for this request; 0 when it was already loaded |
| `cold_start` | bool | true when this request had to load the model |
| `input_hash` | str | HMAC-SHA256 of your text (64 hex characters); the text itself is not stored |
| `inference_id` | int | id of the row in `inferences` |
| `served_at` | str | ISO 8601 UTC timestamp written by the database |
| `logged` | bool | always true on a 200 response |
| `log_backend` | str | `supabase` in production, `memory` when run without a database |

## Endpoints

### `POST /encoder_attention`
Runs our hand-written encoder block (`src/transformer.py`, 4 heads, d_model 32, untrained, seeded) on up to 16 tokens.

Request: `{"text": "the cat sat on the mat", "use_positional_encoding": true, "seed": 0}` (all optional; `text` max 200 chars)

Response adds: `tokens` (list of str), `attention` (tokens × tokens, averaged over heads, every row sums to 1),
`heads` (heads × tokens × tokens), `use_positional_encoding` (bool), `config` (dict).
Teaching point: with `use_positional_encoding: false`, repeated words get identical attention rows.

### `POST /bert_fillmask`
Request: `{"text": "The cat sat on the [MASK].", "top_k": 5, "auto_mask": true}`
`top_k` 1-10. If the text has no `[MASK]` and `auto_mask` is true (default), the longest informative word in the first
sentence is masked for you, so a plain paragraph works (useful for a Compare tab).

Response adds: `predictions`: list of `{token_str, score, sequence}` (best first), `masked_text` (what BERT saw),
`masked_word` (the word that was hidden, or null if you supplied `[MASK]`).

### `POST /gpt2_continue`
Request: `{"text": "...", "max_new_tokens": 40, "seed": 42}` (`max_new_tokens` 1-100). Nucleus sampling
(top-p 0.92, temperature 0.8); the same text and seed give the same output.

Response adds: `output` (the continuation only, without the prompt), `new_tokens` (int).

### `POST /t5_summarize`
Request: `{"text": "...", "max_new_tokens": 60}` (8-150). Beam search with 2 beams.

Response adds: `output` (the summary), `input_tokens` (int), `input_truncated` (true if cut at T5's 512 tokens).

### `GET /benchmarks`
Refreshes and reads the Supabase materialized view `public.benchmarks`.

Response: `{"rows": [...], "source": "...", "note": "..."}`. Each row:

| Column | Type | Meaning |
|---|---|---|
| `model_name` | text | as in `model` above |
| `bucket_kind` | text | `hour` (one row per model per hour) or `all_time` (one row per model) |
| `bucket` | timestamptz | start of the hour (UTC); null for `all_time` |
| `n_calls` | int | number of logged calls |
| `median_latency_ms`, `p95_latency_ms`, `mean_latency_ms` | float | server-side latency statistics |
| `cold_starts` | int | how many of those calls loaded the model |
| `last_served_at` | timestamptz | most recent call |

The Streamlit tier can read the same view **directly** from Supabase with the anon key (read-only):
`GET https://<project-ref>.supabase.co/rest/v1/benchmarks?bucket_kind=eq.hour&order=bucket.asc`
with headers `apikey: <anon key>` and `Authorization: Bearer <anon key>`. The anon key cannot read `inputs` or
`inferences`, and nothing in the Streamlit tier should ever write.

### `GET /healthz`
Fast; never loads a model. `{"status": "ok", "version", "database": "ok" | "not_configured" | "error",
"log_backend", "models_loaded": [...], "max_loaded_models", "model_dtype", "memory_mb"}`

### `GET /version`
`{"version", "git_sha", "models": {"bert", "gpt2", "t5", "encoder"}, "model_dtype", "python", "torch", "transformers"}`

## Example (Python, `requests`)

```python
import time, requests
BASE = "https://trioformer-api.onrender.com"
t0 = time.perf_counter()
r = requests.post(f"{BASE}/t5_summarize", json={"text": paragraph}, timeout=120)
waited_ms = (time.perf_counter() - t0) * 1000          # end-to-end, what the user felt
if r.ok:
    body = r.json()
    print(body["output"], body["latency_ms"], waited_ms)  # server-side vs end-to-end: label them separately
else:
    print("API error", r.status_code, r.json().get("detail"))
```
