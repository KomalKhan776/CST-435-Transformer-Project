# Rubric audit: Product 5B TrioDeck

The brief has no separate scoring table, so this audit checks every Build Step, the Deployment Reflection and the
Deliverables line by line. **Met** = done in the code or docs. **Needs you** = can only be done with your accounts,
your deployed URLs, or your own words. Checked against the code in this zip on 14 Dec 2026.

| # | Requirement (from the brief) | Status | Evidence |
|---|---|---|---|
| 1a | Streamlit app lives in `ui/` of a fork/branch of the team repo | Met (fork: needs you) | `ui/app.py`; Walkthrough step 1 makes the fork |
| 1b | README documents which team repo and which Render service the UI targets | Needs you | Placeholders in `README_5B.md` ("Team repository targeted", "Deployed Render service targeted") |
| 2a | FastAPI base URL and Supabase anon key read from Streamlit secrets | Met | `ui/triodeck/config.py` `load_settings(st.secrets)`; `ui/.streamlit/secrets.toml.example` |
| 2b | No key committed | Met | `ui/.gitignore` ignores `.streamlit/secrets.toml`; only the `.example` ships; Walkthrough step 4 checks GitHub |
| 2c | Service-role key never appears in the Streamlit tier | Met, enforced | `config.py` refuses `service_role` JWTs, `sb_secret_` keys and any `SUPABASE_SERVICE_ROLE_KEY` entry; `tests_ui/test_config.py` |
| 3a | Tab "Concepts": LaTeX derivation of multi-head attention | Met | Q/K/V projections, variance argument for √d_k, softmax rows sum to 1, masks, concat + W^O, pre-norm block |
| 3b | Concepts: sinusoidal vs learned vs rotary positional encodings | Met | Formulas for sinusoidal and RoPE plus a 5-row comparison table (mechanism, parameters, absolute/relative, length, used by) |
| 3c | Tab "My Encoder Block": heatmap from `/encoder_attention` with a positional-encoding toggle | Met | Altair heatmap, `st.toggle` sends `use_positional_encoding`; caption shows row sums = 1 |
| 3d | Tabs "BERT — Fill Mask", "GPT-2 — Continue Text", "T5 — Summarize" | Met | Exact tab names; each calls its endpoint and shows the result plus both latencies |
| 3e | Tab "Compare": one input, three outputs side by side, per-model latency in ms | Met | Three columns, calls run one after another (the free Render service runs one request and one model at a time, so parallel calls would only queue and inflate each wait), cold-start load time shown separately, per-model metrics + labelled table + grouped bar chart |
| 3f | Tab "Latency History": anon-key read of the benchmarks materialized view, median latency per model over time | Met | `ui/triodeck/benchmarks.py` GETs `/rest/v1/benchmarks` with the anon key; line chart of `median_latency_ms` by `bucket` and model (hourly rows), plus all-time table. Column names agreed with the 5A thread |
| 3g | Each tab has a one-paragraph "When to use this archetype" sidebar | Met | Bordered panel in a right-hand column of every tab (`WHEN_TO_USE` in `app.py`). Streamlit's own `st.sidebar` is shared by all tabs, so a per-tab side panel is the faithful way to give each tab its own paragraph |
| 4 | Compare shows server-side `latency_ms` and end-to-end wait, labelled separately | Met | Separate metrics "Server-side latency_ms (logged by FastAPI)" and "End-to-end wait", plus a separate "gap" column and an explanation caption. Honest caveat: the timer runs in the Streamlit app around the HTTPS call, so it excludes the small browser-to-Streamlit hop; the README says so |
| 5 | Fails honestly: surfaces cold-start/unreachable errors, does not crash, never shows fabricated or cached results as live | Met, tested | 10 s connect / 120 s read timeouts (the 5A API docs ask for at least 120 s); 502/503/504 flagged as cold start; failed call replaces the old result; no sample outputs anywhere; live results time-stamped; benchmarks cache (60 s) shows its read time. Tests: `test_cold_start_503_fails_honestly`, `test_unreachable_service_fails_honestly`; every button also clicked with the stub API down, no exceptions |
| 6 | Deployed on Streamlit Community Cloud, verified against the deployed Render service; public URL in README | Needs you | Walkthrough steps 5 and 6; URL placeholder in `README_5B.md` |
| 7 | README confirms no model code and no SQL writes in the Streamlit tier | Met (date: needs you) | "Boundary verification" section in `README_5B.md`; enforced by `tests_ui/test_boundary.py` (no torch/transformers imports, no DB driver, no insert/update/delete/rpc, no POST to Supabase, requirements clean) |
| — | Exercises every endpoint the CLC built | Met | 4 POST endpoints in their tabs; `/healthz` and `/version` in the sidebar; `GET /benchmarks` as a cross-check in Latency History |
| R1 | Reflection: cold-start delay observed and server vs browser gap, and where the gap comes from | Needs you (draft ready) | `docs/5B/REFLECTION_DRAFT.md`, with `[XX]` slots for your numbers; Walkthrough step 6 shows how to measure |
| R2 | Reflection: one thing the deployment made harder, one thing it made possible | Draft ready, rewrite | Same file |
| R3 | Worldview: a number that would have been easier to hide and why you show it; Proverbs 11:1 | Draft ready, rewrite | Same file |
| R4 | 200-300 words, own work, solid academic writing | Needs you | Draft body is 258 words; the brief requires your own words |
| D1 | GitHub URL (fork or branch) | Needs you | README table |
| D2 | Deployed Streamlit Cloud URL | Needs you | README table |
| D3 | Team Render URL targeted | Needs you | README table |
| D4 | Supabase project reference | Needs you | README table |
| D5 | Deployment Reflection in README | Needs you | README section |

## Gaps found during the audit and fixed
* `st.sidebar` would have shown the same paragraph on every tab, which does not satisfy "each tab includes" a
  sidebar → replaced with a per-tab side panel.
* The 5A view stores hourly rows and one `all_time` row per model; charting both would have drawn a false point →
  the chart uses only `bucket_kind = 'hour'` rows and the all-time rows go in a separate table.
* Without a guard, a pasted service-role key would silently work → the app now refuses to start with one.
* Streamlit's `use_container_width` is deprecated → switched to `width="stretch"` and required Streamlit ≥ 1.50.
* Running tests from the repo root could pick up the team's 5A `conftest.py` (which may import torch) →
  `run_tests.bat` uses its own `tests_ui/pytest.ini`.

## Depends on the 5A service (confirmed with the 5A build)
Endpoint bodies and replies, `latency_ms` excluding model load, `{rows: [...]}` from `GET /benchmarks`,
`public.benchmarks` with `GRANT SELECT ... TO anon`, and a `bucket` time column. If your team's deployed 5A differs,
the client accepts common alternative key names, and the Latency History tab says which columns it found.
