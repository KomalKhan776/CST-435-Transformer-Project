# Model card: TrioFormer service

TrioFormer serves three pretrained checkpoints it did not train, plus one small hand-written encoder block. This card
describes how they are used here; each checkpoint's own model card on Hugging Face is the authority on its training
data and known biases.

| | BERT | GPT-2 | T5 | Hand-written encoder |
|---|---|---|---|---|
| Checkpoint | `distilbert/distilbert-base-uncased` | `distilbert/distilgpt2` | `google-t5/t5-small` | `src/transformer.py` |
| Parameters | 66 M | 82 M | 60 M | 46 K in total, 12.7 K in the block (d_model 32, 4 heads) |
| Authors | Hugging Face (distilled from Google's BERT) | Hugging Face (distilled from OpenAI's GPT-2) | Google | this team |
| License | Apache 2.0 | Apache 2.0 | Apache 2.0 | course project |
| Trained on (per original cards) | English Wikipedia + BookCorpus | OpenWebTextCorpus | C4 web crawl + supervised task mixture | nothing: seeded random weights |
| Task here | fill one masked word | continue text | summarize | show attention weights |
| Settings | top-k 1-10 | nucleus sampling, top-p 0.92, temperature 0.8, repetition penalty 1.2, seed 42 | beam search, 2 beams, no repeated 3-grams | 16 tokens max |
| Input limit | 512 tokens (start kept) | 512 tokens (end kept) | 512 tokens (start kept) | 16 tokens |
| Precision on Render | bfloat16 | bfloat16 | bfloat16 | float32 |

## Intended use

A teaching demo for an L&D team comparing transformer archetypes and their cost. Outputs are model guesses for
discussion, not answers, decisions or published text.

## Out of scope

Anything that affects a person (grading, hiring, health, legal or financial advice); factual question answering;
non-English text (all three checkpoints are English-centric); long documents (everything past 512 tokens is cut).

## Known limitations

* **Small checkpoints.** The distilled and small versions keep the architectures but lose quality: expect
  DistilGPT-2 to drift off topic, repeat itself and state invented facts with confidence, and T5-small to copy
  sentences from the input rather than write a true abstract.
* **Inherited bias.** All three learned from large web and book corpora and reproduce their stereotypes (for example,
  gendered occupations in BERT's fill-mask predictions). This service has not measured or mitigated that.
* **bfloat16 on Render** makes scores slightly less precise than float32; top-ranked words can occasionally swap.
* **The hand-written encoder is untrained.** Its heatmap shows the mechanism, not linguistic understanding.

## Example outputs

Real outputs from the live Render service (https://trioformer-api-l0rn.onrender.com) on 2026-12-18, copied without editing. Same input to all three:

> Transformers changed natural language processing by replacing recurrence with attention. Encoder models such as
> BERT read a whole sentence at once, decoder models such as GPT-2 write one token at a time, and encoder-decoder
> models such as T5 read first and then write. Engineering leaders need to know which one fits which job and what each
> one costs to run.

* **BERT (DistilBERT, fill-mask).** The service hid the first word, `Transformers`. Top 5 guesses with scores:
  `turing` 0.167, `programmers` 0.058, `ibm` 0.042, `automation` 0.026, `apple` 0.023. The right word is not in the
  top 5; the guesses are plausible "things that changed NLP", which shows BERT reads the whole sentence but a small
  model's vocabulary knowledge is shallow. Warm latency about 3.3 s.
* **GPT-2 (DistilGPT-2, 30 new tokens).** Continuation: *" The problem is that the new algorithms can only fit parts
  of their model into several different versions of them (e: they cannot make up much more than"*. Fluent-sounding
  but meaningless and cut off mid-sentence: the drift described above. Warm latency about 10.6 s.
* **T5 (T5-small, summarize).** Summary: *"Transformers changed natural language processing by replacing recurrence
  with attention. encoder-decoder models such as BERT read a whole sentence at once. engineers need to know which one
  fits which job and what each one costs to run."* Mostly copied sentences, and it introduces a factual error by
  merging two clauses (BERT is an encoder, not an encoder-decoder model). Warm latency about 16.3 s.
* **Hand-written encoder.** For "the cat sat on the mat": a 6×6 attention matrix whose rows sum to 1.000, in about
  1 ms. Untrained, so the pattern shows the mechanism only.

All three outputs were the same on every repeated call (decoding is deterministic), and every call was logged to
Supabase with `"logged": true`.

## Data handling

Inputs are not stored: only an HMAC-SHA256 hash, the length and the outputs are logged (see README, "Data: what is
logged and what is not").
