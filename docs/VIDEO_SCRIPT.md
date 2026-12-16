# Video outline (3 to 5 minutes, each team member records their own)

The brief requires three things: (1) the product working end to end, (2) the theory and how it is implemented,
(3) your individual contribution. Times are suggestions. Speak in your own words; these are prompts, not a script to read.

Before recording: open `https://<your-service>.onrender.com/healthz` a minute early so Render is awake. Have these tabs
ready: Render `/docs`, Supabase Table Editor (`inferences`), GitHub repo (Actions tab green), `src/transformer.py`.

## 0:00 to 0:20 Introduction
Your name, team, the product in one sentence: "TrioFormer runs BERT, GPT-2 and T5 side by side on one paragraph and
logs the cost of every call, so an L&D team can show leaders which transformer fits which job."

## 0:20 to 2:00 The product working, end to end (on Render, not localhost)
1. Show the three-cloud picture in the README for five seconds: Render computes, Supabase stores, 5B displays.
2. In `/docs`, run `POST /bert_fillmask` with a paragraph. Point at `masked_word`, the predictions and `latency_ms`.
3. Run `POST /gpt2_continue` with the same paragraph. Point out that the output is only the continuation.
4. Run `POST /t5_summarize`. Compare the three `latency_ms` values out loud.
5. Switch to Supabase → `inferences`: the three new rows, with model name, output and latency, and no input text.
   Open `inputs`: only a hash.
6. Run `GET /benchmarks`: medians per model. If a call had `cold_start: true`, say what `load_ms` means.
7. (If your 5B app is live, show its Compare tab for 15 seconds instead of steps 2-4.)

## 2:00 to 3:45 Theory and how we implemented it
1. Open `src/transformer.py`. Scaled dot-product attention: one sentence on Q, K, V and why we divide by √d_k.
2. Multi-head attention: 4 heads, reshape to (batch, heads, tokens, d_k), concatenate, `W_O`.
3. Positional encoding: sines and cosines; without it, attention ignores order.
4. The pre-norm block with two residual connections.
5. Run `POST /encoder_attention` twice, positional encoding on and off; show that the two "the" rows become identical
   when it is off. Connect it to the permutation-equivariance test.
6. Show the loss-curve picture: matched initialization, the two curves overlap, timing is similar.
7. One sentence per archetype on why the latency ranking is BERT < GPT-2 < T5 (one pass vs one pass per token vs
   encoder + beam decoding), and the 512 MB tradeoff.

## 3:45 to 4:45 Your individual contribution
What you personally did (from your `CONTRIBUTION.md`): which files, which decisions, which problems you solved, and
what you would do next. Be specific; "I wrote the migration and the hashing" beats "I helped with the backend".

## 4:45 to 5:00 Close
The responsibility you accept by shipping this, in one sentence (from your worldview reflection).
