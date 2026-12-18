# TrioDeck (Product 5B):

---

## TrioDeck: Streamlit interface (individual, Product 5B)

| Deliverable | Link / value |
|---|---|
| 1. GitHub (my fork or branch) | https://github.com/KomalKhan776/CST-435-Transformer-Project (branch `main`, folder `ui/`) |
| 2. Deployed Streamlit Cloud app | https://xvjdscwbmksbf2ns9hvidp.streamlit.app |
| 3. Team Render service this interface targets | https://trioformer-api-l0rn.onrender.com |
| 4. Supabase project reference | `hlbddtxvhwfmnddymeus` |
| 5. Deployment Reflection | [below](#deployment-reflection) |

**Team repository targeted:** https://github.com/KomalKhan776/CST-435-Transformer-Project (Product 5A TrioFormer).
**Deployed Render service targeted:** https://trioformer-api-l0rn.onrender.com. The deployed Streamlit app was
verified against this deployed Render service on 2026-12-18, not against a local server.

### What it does
One browser link for the L&D team. Seven tabs, each with a "When to use this archetype" panel:

| Tab | Endpoint / source |
|---|---|
| Concepts | static: LaTeX derivation of multi-head attention; sinusoidal vs learned vs rotary positional encodings |
| My Encoder Block | `POST /encoder_attention`, heatmap of the team's hand-written block, positional-encoding toggle |
| BERT — Fill Mask | `POST /bert_fillmask` |
| GPT-2 — Continue Text | `POST /gpt2_continue` |
| T5 — Summarize | `POST /t5_summarize` |
| Compare | all three on one input, called one after another; server-side `latency_ms` and end-to-end wait shown and labelled separately |
| Latency History | anon-key `GET` of the Supabase `benchmarks` materialized view; median latency per model over time (cross-check via `GET /benchmarks`) |

The sidebar calls `GET /healthz` and `GET /version`, so every endpoint the team built is exercised.

### Layout
```
ui/
  app.py                     Streamlit app (entry point on Streamlit Cloud: ui/app.py)
  triodeck/api_client.py     HTTPS client for FastAPI; measures end-to-end time, never invents results
  triodeck/benchmarks.py     read-only GET of the Supabase view through its REST API
  triodeck/config.py         reads st.secrets; refuses a service-role / secret key
  requirements.txt           streamlit, requests, pandas, altair (no torch, no DB driver)
  .streamlit/secrets.toml.example
  run_local.bat, run_tests.bat
tests_ui/                    pytest: config safety, failure handling, boundary checks
```

### Secrets
The FastAPI base URL and the Supabase anon key are read from `st.secrets`: `ui/.streamlit/secrets.toml` locally
(git-ignored by `ui/.gitignore`) and the Streamlit Cloud secrets manager when deployed. No key is committed.
`config.py` stops the app if the key it is given is a `service_role` JWT or an `sb_secret_` key, or if a
`SUPABASE_SERVICE_ROLE_KEY` entry is present, so the service-role key cannot appear in this tier.

### Two latencies, labelled separately
* **Server-side `latency_ms`**: model inference time measured by FastAPI and logged to Supabase (excludes model load).
* **End-to-end wait**: measured by the app from sending the HTTPS request to receiving the reply. It adds network
  transit, TLS, Render's proxy, queueing and JSON serialisation. The gap is shown as its own number.
  Note: Streamlit makes the call from its server, so this is the wait the user experiences for the model result,
  excluding the small browser-to-Streamlit hop.

### Failing honestly
Timeouts (120 s read, for Render cold starts), connection errors and HTTP 4xx/5xx are shown as warnings or errors
with what to do next. A failed call clears that tab's previous result, and the app never shows a stand-in, sample
or cached model output. Each live result is stamped with the time it was requested. The benchmarks view is
re-read at most every 60 s and the read time is shown; "Refresh now" re-reads immediately.

### Boundary verification
* **No model code:** `ui/` imports no `torch`, `transformers` or other ML library, and `ui/requirements.txt`
  installs none. Every inference is an HTTPS call to the Render service.
* **No SQL writes:** `ui/` contains no database driver and no Supabase client library. Its only Supabase call is
  an HTTP `GET` of `/rest/v1/benchmarks` with the anon key, which has `SELECT` on that view only. Every write to
  `inputs` and `inferences` happens server-side in FastAPI with the service-role key held on Render.
* These rules are enforced by `tests_ui/test_boundary.py` (run `ui/run_tests.bat`), and I confirmed them on the
  deployed app on `<date>`.

### Run it locally (Windows)
Double-click `ui/run_local.bat`. The first run installs packages and creates `ui/.streamlit/secrets.toml` for you
to fill in. Tests: double-click `ui/run_tests.bat`.

### Measurements from the deployed app (2026-12-18)
Three **Compare** runs on https://xvjdscwbmksbf2ns9hvidp.streamlit.app, each with a different short paragraph (35 to
40 words), exported from the app's CSV button. The Render service keeps one model in memory, and Compare calls
BERT → GPT-2 → T5 in turn, so **every call was a cold start**: the model load (`load_ms`) is not in `latency_ms`
but is part of what the user waits. "Other overhead" is the gap minus the load: network, TLS, Render's proxy,
queueing and JSON.

| Run | Model | server `latency_ms` | end-to-end wait | gap | of which model load | other overhead |
|---|---|---:|---:|---:|---:|---:|
| 1 | BERT | 2,206 | 13,375 | 11,169 | 11,038 | 131 |
| 1 | GPT-2 | 29,911 | 34,132 | 4,221 | 3,290 | 931 |
| 1 | T5 | 8,794 | 13,160 | 4,366 | 3,110 | 1,256 |
| 2 | BERT | 1,805 | 6,310 | 4,506 | 2,888 | 1,618 |
| 2 | GPT-2 | 10,908 | 14,697 | 3,789 | 2,599 | 1,190 |
| 2 | T5 | 6,002 | 10,103 | 4,101 | 2,897 | 1,204 |
| 3 | BERT | 1,721 | 6,363 | 4,641 | 3,100 | 1,541 |
| 3 | GPT-2 | 11,105 | 15,208 | 4,102 | 2,613 | 1,489 |
| 3 | T5 | 7,213 | 11,890 | 4,677 | 3,093 | 1,584 |

All times in ms. Run 1 came straight after the Render service restarted (one HTTP 502 from Render a few minutes
earlier, recovered in about a minute), which is why BERT's load took 11 s and GPT-2's first generation was slow.
Runs 2 and 3 are the typical case: about 3 s to load each model plus 1.2 to 1.6 s of other overhead on every call.
Cold start of the whole service after 20+ minutes idle (sidebar **Check service status**): `<XX>` ms.

### Deployment Reflection
`<paste your own 200-300 word reflection here; docs/5B/REFLECTION_DRAFT.md is a starting point to rewrite>`
