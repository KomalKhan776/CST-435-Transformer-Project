# TrioDeck walkthrough (Product 5B), step by step for Windows

You do **not** train anything for 5B. The models run on the team's Render service (5A). TrioDeck only calls it.
Budget about 1 to 1.5 hours. Do the steps in order; each one says how you know it worked.

**Before you start you need:** the team's Render URL (5A), the Supabase project URL and **anon** key, a GitHub
account, and Python 3.12 (python.org, tick "Add python.exe to PATH" when installing).

## Step 1. Put the files into your fork (10 min)
1. On GitHub, open the team's 5A repository and click **Fork** (or make a branch called `triodeck` if your team
   prefers branches).
2. Clone it in VS Code: **Ctrl+Shift+P → Git: Clone** → paste your fork's URL → choose a folder → **Open**.
3. Unzip `triodeck.zip` and copy its contents (`ui/`, `tests_ui/`, `docs/5B/`, `README_5B.md`) into the root of the
   cloned folder. If Windows asks to merge folders, say yes. Nothing in the zip overwrites a 5A file.
4. **Works when:** VS Code's Explorer shows `ui/app.py` next to the team's own folders.

## Step 2. Find your three secret values (5 min)
1. **API_BASE_URL**: Render dashboard → the team's service → the URL at the top, e.g. `https://trioformer.onrender.com`
   (no slash at the end). Open `<that URL>/healthz` in your browser; it should say `"status":"ok"` (the first
   visit can take up to a minute while Render wakes it).
2. **SUPABASE_URL**: Supabase → your project → **Project Settings → Data API** (or **API**) → Project URL.
3. **SUPABASE_ANON_KEY**: Supabase → **Project Settings → API Keys** → the **anon / public** key (or the
   **Publishable** key, starting `sb_publishable_`). **Never** copy the `service_role` or `sb_secret_` key; the app
   will refuse to start if you do.

## Step 3. Run it on your computer (10 min)
1. In File Explorer open the `ui` folder and **double-click `run_local.bat`**.
2. First run: it installs packages, then opens `secrets.toml` in Notepad. Paste your three values between the quotes,
   save, close Notepad, and double-click `run_local.bat` again.
3. Your browser opens **http://localhost:8501**. Keep the black window open while you use it.
4. Click **Check service status** in the sidebar, then try each tab.
5. **Works when:** the Compare tab shows three outputs with two latency numbers each, and Latency History shows a
   chart. If you see a yellow "cold-starting" warning, wait a minute and press the button again.
6. Optional: double-click `run_tests.bat`. **Works when:** it ends with `19 passed`.

## Step 4. Push to GitHub (5 min)
In VS Code: **Source Control** (Ctrl+Shift+G) → type the message `Add TrioDeck Streamlit interface (5B)` → **Commit**
→ **Sync Changes**. Then check on github.com that `ui/.streamlit/secrets.toml` is **not** there (only the
`.example` file should be). If it is, delete it from GitHub and rotate the anon key in Supabase.

## Step 5. Deploy on Streamlit Community Cloud (10 min)
1. Go to **share.streamlit.io** and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: your fork. Branch: `main` (or `triodeck`). **Main file path: `ui/app.py`**.
4. Click **Advanced settings**: choose **Python 3.12**, and in **Secrets** paste the same three lines you put in
   `secrets.toml`. Save.
5. Pick a custom app URL if you like, then click **Deploy**. The first build takes a few minutes.
6. **Works when:** the app opens at `https://<something>.streamlit.app` and the sidebar status check is green.
   Run each tab once on the deployed app (this also adds logged rows to Supabase).

If you change secrets later: app page → **⋮ → Settings → Secrets**.

## Step 6. Measure for your reflection (15 min)
Write the numbers down as you go; the reflection asks for them.
1. **Cold start:** leave the Render service idle for 20 minutes (the free tier sleeps after 15). Open the deployed
   TrioDeck and press **Check service status**. The milliseconds it shows is your cold-start delay. Also run
   Compare once straight after and note any "cold start: model load" captions.
2. **Gap:** run Compare 3 to 5 times while the service is warm. Note the server-side `latency_ms`, the end-to-end
   wait, and the gap for each model.
3. Take screenshots of Compare and Latency History for your video and README.

## Step 7. Fill in the README (20 min)
1. Open `README_5B.md`, copy everything below the line into the fork's `README.md`, and fill in every `<...>`.
2. Rewrite `docs/5B/REFLECTION_DRAFT.md` **in your own words** with your measured numbers, 200 to 300 words, and
   paste it under **Deployment Reflection**.
3. Commit and sync again. Check that the README links open.
4. Go through `docs/5B/RUBRIC_AUDIT.md`; every "needs you" item should now be done.

## If something goes wrong
| You see | Do this |
|---|---|
| "TrioDeck is not configured: Missing secrets" | Secrets not pasted, or names misspelled. Copy them from `secrets.toml.example`. |
| "...is a Supabase secret key" | You pasted the service-role key. Use the anon / publishable key. |
| Yellow "cold-starting" / HTTP 503 | Render is waking up. Wait 60 s and retry. |
| Latency History: HTTP 401/403 | The team must run `GRANT SELECT ON public.benchmarks TO anon;` in Supabase. |
| Latency History: HTTP 404 | The view is not named `benchmarks` or is not in the `public` schema; set `BENCHMARKS_VIEW` in secrets. |
| Streamlit Cloud: `ModuleNotFoundError: triodeck` | Main file path must be `ui/app.py`, not `app.py`. |
