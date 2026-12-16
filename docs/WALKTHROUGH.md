# Your walkthrough: from this zip to a graded submission

Everything that can be built without your accounts is done: the encoder block, tests, benchmark, API, database
migration and a report draft. What is left needs your GitHub, Supabase and Render accounts, your voice and your own
words. Do the steps in order; each one says how you know it worked. Budget about 2 hours, mostly waiting on installs
and the Render build.

**Nothing here needs a GPU or any training on your computer.** The three models arrive already trained. The only
training is the encoder benchmark, which takes about 30 seconds.

## Step 1. Run it on your computer (one double-click)

1. You need **Python 3.12** (you already installed it for Seq-Sight; "Add python.exe to PATH" must have been ticked).
2. Unzip `trioformer.zip` (right-click → Extract All). Do not run anything from inside the zip.
3. Open the `trioformer` folder and **double-click `run_local.bat`**.
   * First run: it creates `.venv`, installs the packages (5-10 minutes) and downloads the three models
     (about 800 MB into the `.hf_cache` folder). Later runs start in about 20 seconds.
   * When it is ready, your browser opens **http://localhost:8000/docs**.
   * Keep the black window open while you use it. Close it (or press Ctrl+C) to stop.
4. In the docs page click **POST /t5_summarize → Try it out → Execute**. **Works when:** the response shows a
   summary, `latency_ms`, and `"logged": true`.
5. With the black window still open, double-click **`smoke_test.bat`** and press Enter. **Works when:** it ends
   with "All endpoints answered."

## Step 2. Tests and benchmark (2 minutes)

1. Double-click **`run_tests.bat`**. **Works when:** the last line says `46 passed, 4 skipped`
   (the 4 skipped tests need a test database; GitHub runs them for you in step 3).
2. Double-click **`run_benchmark.bat`**. **Works when:** it prints two lines with final loss around 0.001 and opens
   the loss-curve picture. Your timings will differ from mine; that is fine. If you want your own numbers in the
   README table, copy them from the printout.

## Step 3. Put it on GitHub (10 minutes)

The brief says to fork the course's Three-Cloud Product Template. If your instructor gave you a template repository:
click **Fork** on it, then clone your fork, copy everything from this `trioformer` folder into it (replace files
when asked) and push. If not, create a new empty repository called `trioformer` on github.com and run these lines
in VS Code's terminal, inside the `trioformer` folder:

```bash
git init
git add .
git commit -m "TrioFormer: FastAPI + Supabase transformer comparison service"
git branch -M main
git remote add origin https://github.com/<you>/trioformer.git
git push -u origin main
```

`.env` and `.venv` are listed in `.gitignore`, so your password and the 1 GB of packages are not uploaded.
**Works when:** the repository's **Actions** tab shows a green check for "CI" (about 5 minutes). Make the repository
public, or add your instructor and teammates.

**Then check memory before using Render (15-25 minutes, no work for you):** Actions tab → **Memory check (512 MB,
0.1 CPU)** → **Run workflow** → Run. When it finishes, open the run and read the summary at the top.
**Fits when:** "Killed for running out of memory: false" and the calls show status 200. Note the peak memory and the
latencies for the README; label them "simulated Render Free on GitHub Actions", not Render numbers. If it was killed,
read "If Render runs out of memory" below before deploying.

## Step 4. Supabase (15 minutes)

1. supabase.com → **New project** (name `trioformer`, choose a region near you, save the database password).
2. Left menu → **SQL Editor** → **New query**. Open `db/migrations/001_trioformer.sql` in VS Code, copy all of it,
   paste it, press **Run**. **Works when:** it says "Success. No rows returned". In **Table Editor** you now see
   `inputs` and `inferences`.
3. Top of the page → **Connect** → **Session pooler** → copy the URI. It looks like
   `postgresql://postgres.<ref>:[YOUR-PASSWORD]@aws-0-<region>.pooler.supabase.com:5432/postgres`.
   Replace `[YOUR-PASSWORD]` with your database password. Use the **Session pooler**, not "Direct connection":
   Render cannot reach the direct one.
4. In the `trioformer` folder, copy `.env.example` to a new file called `.env` and paste that URI after
   `DATABASE_URL=`. Also type any long random text after `HASH_PEPPER=`.
5. Close and re-open `run_local.bat`, then run `smoke_test.bat` again. **Works when:** the first line says
   `database=ok`, and Supabase → Table Editor → `inferences` shows new rows.
6. Write down for the README: the **project reference** (Project Settings → General → Project ID).
   For Product 5B you will also need the **Project URL** and the **anon public key** (Project Settings → API).

## Step 5. Render (20 minutes, mostly waiting)

1. render.com → **New +** → **Blueprint** → connect GitHub → pick your `trioformer` repository. Render reads
   `render.yaml` and shows one web service, `trioformer-api`.
2. It asks for `DATABASE_URL`: paste the same Session pooler URI as in step 4. (`HASH_PEPPER` is generated for you.)
3. Click **Apply**. The build installs PyTorch and downloads the models: 10-15 minutes.
4. **Works when:** the service shows "Live", and opening `https://<your-service>.onrender.com/healthz` in a browser
   shows `"status":"ok"` and `"database":"ok"`.
5. Double-click `smoke_test.bat` and paste your Render URL. The first call can take a minute (waking up and loading).
   **Works when:** "All endpoints answered." Run it 3 to 4 more times so each model has some calls logged, then look
   at `/benchmarks`, and note the `memory_mb` value in `/healthz`.
6. Free tier note: the service sleeps after 15 minutes idle. Open `/healthz` a minute before you record your video.

### If Render runs out of memory

Render's Events or Logs tab says something like "Ran out of memory (used over 512MB)" and the service restarts.
This build already uses the smallest honest settings (one model at a time, half-precision weights, CPU-only PyTorch).
Options, in order:
1. Check that the build log shows `torch-2.15.0+cpu`. If it says it fell back to the default build, that build is
   much bigger; tell Claude the line you see.
2. Upgrade the service for the days you need it: Render dashboard → the service → **Settings → Instance Type →
   Standard (2 GB)**. Render charges by the second, so a few days costs a few dollars; switch back to Free after grading.
   With 2 GB you can also set `MAX_LOADED_MODELS=3` and `MODEL_DTYPE=float32` under **Environment**.
3. Ask your instructor whether another host is acceptable; do not change hosts without asking, because the brief
   names Render.
Whatever happens, write it in the report: it is exactly the "compute profile" evidence the brief asks for.

## Step 6. Fill in the README (15 minutes)

1. Replace every `TODO` in `README.md`: GitHub URL, Render URL, Supabase project reference, video links, the
   GitHub user name in the CI badge, and the team section.
2. Open `https://<your-service>.onrender.com/benchmarks`, take the `all_time` rows, and put the median and p95
   numbers into the **[bracketed]** places in the Engineering Report. Use your numbers, not mine.
3. **Rewrite the report in your own words.** It is your individual report: read each paragraph, keep the facts,
   change the sentences so they sound like you, and change anything you would not say. The worldview reflection in
   particular should be your own conviction.
4. Copy `docs/CONTRIBUTION.md`, fill it in with what you actually did, and link it from the README.
5. Commit and push. Render redeploys by itself.

## Step 7. Video (3 to 5 minutes)

Use `docs/VIDEO_SCRIPT.md` as an outline. It must show the product working end to end on Render (not localhost),
explain the concepts and how they are implemented, and describe your individual contribution. Upload it (YouTube
unlisted or your school's video tool) and put the link in the README.

## What to tell Claude if something breaks

Copy the first red error line (or the Render log line) into the chat. Common ones:
* `No module named api`: you ran a command from the wrong folder; use the .bat files, which always run from the right place.
* `database: error` in `/healthz`: the `DATABASE_URL` is wrong or still has `[YOUR-PASSWORD]` in it.
* `503 ... could not be loaded`: the model download failed during the build; open Render → Manual Deploy →
  **Clear build cache & deploy**.
