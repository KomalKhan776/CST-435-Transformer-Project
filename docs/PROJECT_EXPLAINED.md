# TrioFormer explained (study guide for your video and your instructor's questions)

## 1. The problem in one paragraph

A learning-and-development team has to explain to engineering leaders which kind of transformer fits which job.
Slides are not convincing; a live demo with real numbers is. TrioFormer takes one paragraph and runs three famous
model families on it: BERT guesses a hidden word, GPT-2 keeps writing, T5 writes a summary. It times each one on the
server and writes every call to a database, so after a few weeks the team has real cost numbers, not opinions.
We also wrote a transformer encoder block ourselves, to show we understand what is inside these models.

## 2. What happens when someone calls the API

1. A client (the Streamlit app in 5B, the `/docs` page, or `smoke_test.bat`) sends `POST /t5_summarize {"text": "..."}`.
2. **FastAPI** checks the input: it must be text, not empty, at most 4,000 characters. Otherwise: HTTP 422.
3. If T5 is not in memory, it is **loaded** from disk (that is a "cold start"; the time is reported as `load_ms`).
4. The server starts a stopwatch, turns the text into tokens, runs the model, turns tokens back into words, and
   stops the stopwatch. That is `latency_ms`.
5. The server **writes to Supabase**: a hash of the text into `inputs`, and the model name, output and latency into
   `inferences`. Only after the write succeeds does it answer. If the database is down, the answer is HTTP 503.
6. In the background the `benchmarks` view is refreshed, so the medians include the new call.

Three clouds, three jobs: Streamlit shows (5B), FastAPI on Render thinks, Supabase remembers.

## 3. The three archetypes in plain words

| | BERT (encoder-only) | GPT-2 (decoder-only) | T5 (encoder-decoder) |
|---|---|---|---|
| Reads | the whole sentence at once, both directions | only the words before the current one | the whole input (encoder), then writes (decoder) |
| Trained to | fill in hidden words | predict the next word | turn one text into another |
| Our endpoint | `/bert_fillmask` | `/gpt2_continue` | `/t5_summarize` |
| Cost | one forward pass | one forward pass **per new token** | one encoder pass + one decoder pass per token (× beams) |
| Good for | classification, tagging, search, fill-in | drafting, autocomplete | summarizing, translating, rewriting |
| Checkpoint we use | DistilBERT (66 M parameters) | DistilGPT-2 (82 M) | T5-small (60 M) |

"Distil" means a smaller student model trained to copy a big teacher: about 40% smaller, a bit less accurate,
much cheaper. We use them because Render's free server has 512 MB of memory.

## 4. The encoder block we wrote (`src/transformer.py`)

* **Scaled dot-product attention.** Every token makes a query `q`, a key `k` and a value `v` (three learned
  matrices). The score between token i and token j is `q_i · k_j / √d_k`. Softmax turns each row of scores into
  weights that sum to 1. The output for token i is the weighted average of all values. Dividing by `√d_k` stops the
  scores growing with the vector size, which would make softmax put almost all weight on one token and kill gradients.
* **Multi-head attention.** Do that 4 times in parallel with different matrices (4 "heads"), each looking at a slice of
  the features, then glue the results together and mix them with one more matrix `W_O`. Different heads can look for
  different relationships.
* **Sinusoidal positional encoding.** Attention by itself has no idea of word order: shuffle the words and you get the
  same outputs, shuffled. We add a fixed pattern of sines and cosines of different wavelengths to each position's
  vector, so position 3 looks different from position 7.
* **The block.** `x + Attention(LayerNorm(x))`, then `+ MLP(LayerNorm(...))`. The `x +` parts are **residual
  connections** (they let gradients flow straight through). LayerNorm **before** each part is called **pre-norm**; it
  trains more stably than the original paper's post-norm and is what GPT-2 uses.

### The four required tests, and why they matter
1. **Output shape = input shape**: a block must be stackable.
2. **Attention rows sum to 1**: softmax is over the keys (last axis); a bug in the axis breaks this.
3. **Gradients reach every parameter and the input**: nothing is accidentally detached, so the block can learn.
4. **Permutation equivariance only without positional encoding**: without PE, shuffling the input just shuffles the
   output; with PE it does not. This proves PE is the only source of order information.
Extra: after copying our weights into `torch.nn.TransformerEncoderLayer`, both give the same output to 5 decimal places.

### The benchmark
Same embedding, same head, same starting weights, same batches; only the block differs. Both learn to reverse a
16-token sequence and their loss curves are on top of each other (largest difference 0.0000005). Timing is about the
same in training; PyTorch is a little faster for inference because it has a fused C++ fast path.

## 5. Privacy: what we keep and what we do not

* We keep a **keyed hash** (HMAC-SHA256 with a secret "pepper") of the text, not the text. Same text → same hash, so we
  can count repeats; we cannot turn the hash back into the text. Without the pepper nobody can even test a guess.
* We keep the outputs, latency, model name, parameters and time. We do **not** keep IP addresses, browser info or names.
* For BERT we log only the predicted words, because the "full sentence" output contains the input.
* Weak spot (say it before they ask): a summary or continuation can repeat words from the input.
* The public anon key (used by 5B) can read only the `benchmarks` averages. Row level security blocks the raw tables.

## 6. Questions your instructor is likely to ask

**Q: Why DistilBERT, DistilGPT-2 and T5-small instead of the full models?**
A: Render's free tier has 512 MB of memory. The full models need over 1.5 GB together. The small ones keep the same
architecture, so the comparison between archetypes still holds; I state this tradeoff in the README.

**Q: What exactly does `latency_ms` measure?**
A: Server-side time from tokenizing to decoding, for one request. It excludes model loading (reported as `load_ms`),
the database write and the network. The browser's waiting time is longer; 5B measures that separately.

**Q: Why is GPT-2 slower than BERT on the same text?**
A: BERT does one forward pass. GPT-2 generates 40 tokens, which means 40 forward passes (with a cache of earlier keys
and values so each is cheap, but still sequential). T5 adds an encoder pass and uses 2 beams, so it does even more work.

**Q: Why a materialized view and not a normal view?**
A: A materialized view stores the computed medians, so reading `/benchmarks` is instant and the public key can read
the averages without touching the raw table. The cost is that it must be refreshed; the API refreshes it after each
logged call and before each `/benchmarks` read.

**Q: What does "log before respond" protect against?**
A: A result the user saw but that is missing from the data. If logging fails we return 503, so the dataset the L&D team
uses for its recommendation contains every comparison that anyone actually saw.

**Q: Why pre-norm?**
A: With LayerNorm before each sub-layer, the residual path is a clean identity, so gradients flow through many layers
without exploding; post-norm usually needs learning-rate warm-up to train.

**Q: Why divide by √d_k?**
A: If q and k have d_k independent entries with variance 1, their dot product has variance d_k. Dividing by √d_k brings
it back to 1, so softmax does not saturate.

**Q: What would you change for production?**
A: A paid instance so all three models stay in memory, authentication and rate limits on the API, a retention policy
for `inferences`, and an evaluation of the outputs for bias and accuracy, which this demo does not do.

**Q: What is the hand-written block's attention heatmap showing, if it is untrained?**
A: The mechanics, not language understanding: rows sum to 1, each head differs, and turning positional encoding off
makes repeated words attend identically. That is the permutation-equivariance property made visible.
