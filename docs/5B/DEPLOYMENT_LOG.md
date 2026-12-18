# Deployment log: problems hit while deploying TrioFormer (5A) and TrioDeck (5B), and how each was handled

Date: 2026-12-18. Stack: GitHub (KomalKhan776/CST-435-Transformer-Project) → Render Free (FastAPI,
https://trioformer-api-l0rn.onrender.com) → Supabase Postgres (project `hlbddtxvhwfmnddymeus`) → Streamlit Community
Cloud (https://xvjdscwbmksbf2ns9hvidp.streamlit.app). This is a factual record compiled with AI assistance (see
`docs/AI_USAGE.md`); the numbers come from the live services and the exported CSVs.

| # | What went wrong | How we noticed | Cause | What we did |
|---|---|---|---|---|
| 1 | GitHub Actions tab was empty after the first upload | Actions showed "Get started with GitHub Actions" | Uploading through the GitHub web page skipped files whose names start with a dot: `.github/workflows/ci.yml`, `memory-check.yml`, `.gitignore`, `.env.example` | Recreated the two workflow files with GitHub's "Create new file" page directly inside `.github/workflows/`. A first attempt put them in the repository root, where GitHub ignores them |
| 2 | A green memory-check run did not by itself prove the service fits in 512 MB | Read the workflow's job summary instead of trusting the tick | The job only fails if a call fails; an out-of-memory kill is reported in the summary | Summary showed 15/15 calls OK, container peak 509 MB of 512 MB, not killed. Recorded it as a simulation, not a Render measurement. Very little headroom |
| 3 | Supabase showed the connection as separate fields (host, port, database, user), not one URI | Render needs a single `DATABASE_URL` | Supabase's "Connect" dialog layout | Built the Session pooler URI by hand: `postgresql://<user>:<password>@<host>:5432/postgres`. Used the Session pooler, because Render cannot reach Supabase's direct connection |
| 4 | `/healthz` said `"database":"error"` after the first deploy | Opened `/healthz` | `DATABASE_URL` still contained the placeholder text `YOUR_PASSWORD` | Put the real database password into the URI in Render → Environment, redeployed; `/healthz` then showed `"database":"ok"` |
| 5 | Measurements briefly pointed at the wrong service | `https://trioformer-api.onrender.com/healthz` returned a different JSON shape (`"status":"degraded"`) | Render service names are global; another user already owns `trioformer-api`, so ours got the suffix `-l0rn` | Discarded those results and re-measured against `trioformer-api-l0rn` |
| 6 | Two DistilGPT-2 calls were extremely slow (45 s, and one of several minutes whose HTTP response never arrived although the call was logged) | Mean and p95 in `/benchmarks` far above the median | Not confirmed; most likely CPU throttling on the 0.1-CPU free instance | Reported the median as the fair figure and kept the outliers in the table rather than deleting rows |
| 7 | TrioDeck files did not appear after the first upload | Repository still showed the previous commit | The upload was not committed | Re-uploaded and committed. The hidden `ui/.streamlit/config.toml` was skipped again and recreated with "Create new file" |
| 8 | TrioDeck showed `HTTP 502` from Render during warm testing | Error message in the Compare tab | The service restarted: right after, `/healthz` showed no models loaded and memory back at 260 MB. Most likely it went over 512 MB while switching models (unconfirmed; Render → Events would show "Ran out of memory") | Waited about a minute and retried. The app showed the error honestly instead of crashing or showing old results |
| 9 | The gap between server latency and the user's wait was larger than expected (about 4 to 4.7 s) | Compare CSV exports | Render keeps one model in memory (`MAX_LOADED_MODELS=1`), and Compare switches model on every call, so each call reloads its model (about 2.6 to 3.1 s) | Split the gap into model load and other overhead in the README_5B table. Other overhead (network, TLS, proxy, JSON) is 1.2 to 1.6 s |

**Lessons.** Check the actual numbers, not just the green ticks. On a 512 MB / 0.1 CPU free tier, three transformer
models only fit one at a time, so model switching cost and occasional restarts are part of the real user experience
and should be reported, not hidden.
