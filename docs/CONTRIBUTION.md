# Individual contribution evidence: TODO your name

> Template. Each team member copies this file (e.g. `docs/CONTRIBUTION_<name>.md`), fills it in honestly, and links it
> from the README. The brief asks for (1) key points as bullet points and (2) a list of all the tasks in the project.
> Delete this note when done.

## Key points (bullets)

* TODO: what I built or wrote (files, endpoints, tests)
* TODO: decisions I made and why (e.g. model sizes for 512 MB, hashing instead of storing text)
* TODO: problems I solved (e.g. Render memory, Supabase pooler connection)
* TODO: what I measured (my Supabase latency numbers) and what I concluded
* TODO: my video link and report link

## All project tasks and who did them

| # | Task (from the brief) | Files / evidence | Done by |
|---|---|---|---|
| 1 | Fork the Three-Cloud template; product pitch at the top of the README | `README.md` | TODO |
| 2 | SQL migration: `inputs`, `inferences`, `benchmarks` materialized view; applied to Supabase | `db/migrations/001_trioformer.sql` | TODO |
| 3 | `src/transformer.py`: scaled dot-product attention, multi-head attention, sinusoidal PE, pre-norm encoder block, typed and documented | `src/transformer.py` | TODO |
| 4 | Pytest: shape, attention sums to 1, gradient flow, permutation equivariance without PE | `tests/test_transformer.py` | TODO |
| 5 | Benchmark vs `torch.nn.TransformerEncoderLayer`: matched init, loss curves, single-step timing | `scripts/benchmark_encoder.py`, `docs/benchmark/` | TODO |
| 6 | FastAPI endpoints `/encoder_attention`, `/bert_fillmask`, `/gpt2_continue`, `/t5_summarize`, `/benchmarks`, `/healthz`, `/version` | `api/` | TODO |
| 6b | Log input hash, output and latency to Supabase before responding | `api/store.py`, `api/main.py`, `tests/test_api.py` | TODO |
| 6c | API documented and stable for 5B | `docs/API.md`, `/docs` | TODO |
| 7 | Deploy on Render; Supabase project; links in README | `render.yaml`, README links | TODO |
| 8 | Video (3 to 5 min, each member) | link | each member |
| 9 | Engineering report 750-1000 words: archetype comparison, reflection, worldview reflection | README | each member |
| 10 | Contribution evidence (this file) | this file | each member |
