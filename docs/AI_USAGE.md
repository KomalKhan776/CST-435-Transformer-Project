# AI usage disclosure

> Draft: check it against what you actually did and adjust before submitting. If your course has its own AI policy
> wording, follow that.

**Tool:** Claude (Anthropic), model Claude Opus 5.5, in a Claude project workspace. **Date:** 14 December 2026.

**What I asked for:** I shared the Product 5A/5B brief and asked whether the two parts belong to one project, whether I
needed to train anything on my CPU, and then asked Claude to build Product 5A and check everything against the brief.

**What Claude produced:** the code in this repository (encoder block, tests, benchmark, FastAPI service, Supabase
migration, Render configuration, Windows launchers), the draft README and engineering report, the walkthrough, the API
contract, the study guide and this disclosure. It measured memory use for the 512 MB Render limit and chose the
small checkpoints, half precision and one-model-at-a-time loading.

**What I did myself:** TODO, for example: ran it locally and on Render, created the Supabase project and applied the
migration, collected the latency numbers, rewrote the report in my own words, recorded the video, and checked that
I can explain every part (see `docs/PROJECT_EXPLAINED.md`).

**How I verified it:** TODO, for example: ran `run_tests.bat` (46 passed), the benchmark, and `smoke_test.bat` against
my Render URL; read through `src/transformer.py` line by line.
