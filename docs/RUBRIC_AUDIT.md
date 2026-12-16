# TrioFormer (Product 5A): audit against the brief

The assignment document has a "Rubrics" heading but no rubric table under it, so this audit checks every
requirement in the brief itself. If your instructor posts a separate rubric, send it to Claude and this file will be
re-checked against it.

Status: **Met** = done and tested in this build · **Partly** = done, with a limit stated · **Yours** = only you
(or your team) can do it: accounts, deployment, video, your own words.

## Architecture

| Requirement | Where | Status |
|---|---|---|
| Streamlit interface is not part of 5A | No UI code here; 5B builds it against `docs/API.md` | Met |
| FastAPI on Render hosts three pipelines, one per archetype | `api/models.py`: DistilBERT fill-mask, DistilGPT-2 generation, T5-small summarization (tokenize → model → decode, written with the model classes rather than `transformers.pipeline`, so the timing covers exactly the inference) | Met (small checkpoints, see the 512 MB row) |
| Hand-written encoder block exposed for the teaching tab | `POST /encoder_attention` runs `src/transformer.py` | Met |
| Supabase `inputs` table, one row per submitted prompt, hashed | `db/migrations/001_trioformer.sql`: HMAC-SHA256 hash, length, first/last seen. One row per **distinct** prompt with a `times_seen` counter, so sending the same paragraph to all three models links three inferences to one input | Met (design choice explained in the README) |
| `inferences` table: model name, output, server-side `latency_ms`, `served_at` | Same file; also `task`, `load_ms`, `cold_start`, `params`, `app_version` | Met |
| `benchmarks` materialized view aggregating by model | Per model per hour, and per model all-time: n, median, p95, mean, cold starts | Met |
| Links: GitHub, Render, Supabase reference, presentation, report | README "Links" table with TODO placeholders | **Yours** (after deploying) |

## Build steps

| Step | Where | Status |
|---|---|---|
| 1 Fork the Three-Cloud Product Template; pitch at the top of the README | README opens with the L&D pitch | Pitch Met · **Yours**: fork the template repo and copy these files in (walkthrough step 3) |
| 2 SQL migration for `inputs`, `inferences`, `benchmarks`; applied to Supabase | Migration tested twice in a row on Postgres 16 (idempotent), plus row level security and the anon read grant 5B needs | Written and tested · **Yours**: run it in Supabase SQL Editor (step 4) |
| 3 `src/transformer.py`: scaled dot-product attention, multi-head attention, sinusoidal positional encoding, full encoder block (attention + MLP + residual + pre-norm); typed and documented | All present; a test fails if any public function or method lacks type hints or a docstring | Met |
| 4 Pytest: (a) shape, (b) attention sums to 1, (c) gradient flow, (d) permutation-equivariant only without PE | `tests/test_transformer.py`: all four, plus padding mask, formula check, sinusoid values, and output equal to `torch.nn.TransformerEncoderLayer` with copied weights | Met (15 tests) |
| 5 Benchmark vs `torch.nn.TransformerEncoderLayer`, small synthetic input, matched initialization; loss curves and single-step timing | `scripts/benchmark_encoder.py` → `docs/benchmark/loss_curves.png`, `results.json`; weights copied so step 0 is identical (difference 0.0); same batches; README table | Met |
| 6 `POST /encoder_attention` returns the attention heatmap as a JSON matrix | `attention` (tokens × tokens) and `heads` (heads × tokens × tokens) | Met |
| 6 `POST /bert_fillmask`, `/gpt2_continue`, `/t5_summarize` | `api/main.py`; tested with small offline models of the same classes | Met |
| 6 `GET /benchmarks` reads from the materialized view | Refreshes, then `select * from public.benchmarks` | Met (tested on Postgres) |
| 6 `GET /healthz`, `GET /version` | Health includes database status and memory; version includes git commit and exact checkpoints | Met |
| 6 Each model endpoint logs input hash, output, latency to Supabase **before responding** | `log_then_respond` writes first; a failed write returns 503 instead of the result; tests prove the row exists with the same id and latency, and that the raw text is not stored | Met |
| Service reachable, documented, stable for a classmate's interface | `docs/API.md` (contract, errors, cold-start advice, example client), OpenAPI at `/docs`, versioned 1.0.0, contract agreed with the 5B build | Met · **Yours**: keep the Render service up during grading |

## Presentation, report, deliverables

| Requirement | Where | Status |
|---|---|---|
| Video 3-5 min per member: end-to-end demo, theory + implementation, individual contribution | `docs/VIDEO_SCRIPT.md` outline covering the three required parts | **Yours** |
| Report 750-1000 words in the README | Draft of about 860 words | Draft Met · **Yours**: rewrite in your own words, insert your numbers |
| Report 1: archetypes on (a) native strengths, (b) compute profile with Supabase latency as evidence, (c) realistic use case for each | README §1; latency numbers are **[bracketed]** placeholders because they must come from **your** Supabase | Partly until you insert your `/benchmarks` numbers |
| Report 2: reflection on who can responsibly ship; new responsibilities; explicitly what `inferences` records and deliberately does not | README §2 plus the "Data: what is logged and what is not" table | Met (draft) |
| Report 3: worldview reflection, Luke 12:48; responsibility accepted and one deferred | README §3 | Met (draft; make it your own conviction) |
| Report 4: deploy on Render and Supabase; README with Render link, Supabase reference, video links | `render.yaml`, walkthrough steps 4-5 | **Yours** |
| Contribution evidence: bullet-point key points and a list of all project tasks | `docs/CONTRIBUTION.md` template with the full task list | **Yours** to fill in |

## Gaps found during the audit and fixed

* `transformers` 5.x added about 140 MB just by being imported; pinned 4.46.3, measured, and re-ran all tests.
* GPT-2's sampling seed could be disturbed by a concurrent `/encoder_attention` call; both now share one lock.
* Model files are now read from the build-time download without contacting the internet (faster cold starts).
* The benchmark's "total training seconds" included one-time warm-up for whichever model ran first, which made
  our block look 3× slower; removed, and the timing comparison uses warmed-up medians only.
* A full launcher run (`run_local.py` → API → `smoke_test.py`, all seven endpoints, logging to Postgres) passed.

## Risks you should know about

* **512 MB on Render's free tier is tight.** With one model in memory at a time in bfloat16, measured use above
  PyTorch's own footprint was about 230-470 MB. It may fit or may not; check `memory_mb` in `/healthz`. The walkthrough
  has a "If Render runs out of memory" section (a temporary 2 GB instance is the simplest fix).
* **Not yet run with the real downloaded checkpoints.** My build machine cannot reach Hugging Face, so the API was
  tested with full-size models of the same architecture but random weights, plus small offline models. Your first
  `run_local.bat` downloads the real ones; if any call fails, send Claude the error line.
* Render's CPU-only PyTorch index could not be checked from the build machine either; the build script falls back
  to the normal PyTorch build if needed, and says so in the log.

## Compared with the example README you shared (16 December)

The example is another student's submission, so it was used only as a checklist of sections; no text or numbers
were copied. Gaps it revealed, and what was added (all written for this project and checked against our code):

| Section in the example | Before | Now |
|---|---|---|
| Technical derivation of attention, multi-head attention, tensor shapes | short explanation in `docs/PROJECT_EXPLAINED.md` only | README "Theory" section: equations, why √d_k, shape table for our block, pre-norm, each step tied to the code and its test |
| Positional encodings compared, including rotary (RoPE) | missing | sinusoidal vs learned vs rotary table, T5's relative bias, RoPE derivation (R_mᵀR_n = R_(n−m)); RoPE marked "explained, not implemented" |
| How latency is measured and stored | in the API docs only | README "Latency benchmarking" section, pre-deployment measurements (labelled as such) and a TODO table for your Render numbers |
| Archetype comparison table and recommendation matrix | report prose only | both tables added, plus a qualitative "small open models vs paid LLM API" table (no invented prices) |
| Responsible release section | reflection only | what is built in and what is not done yet, listed plainly |
| Memory evidence for 512 MB | local measurements with random weights | new GitHub workflow runs the real models in a 512 MB / 0.1 CPU container and reports peak memory and whether it was killed |
| Model card | missing | `MODEL_CARD.md` (example outputs left as TODO: they must come from your live service) |
| Checklist of what is verified | missing | README "Checklist": checked only where verified; your steps unchecked |
| Live URLs, Render numbers, video, contribution evidence | placeholders | still yours to fill in; these cannot be produced without your accounts |

Not adopted: the example's report uses seven headings (overview, architecture, ...). Our brief asks for three named
parts (archetype comparison, reflection, worldview reflection), so the report keeps that structure and stays inside
750-1000 words; the extra material lives in the README sections above instead.
