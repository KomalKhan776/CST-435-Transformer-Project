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

TODO: run `smoke_test.bat` against your Render URL and paste one real output per model here (input, BERT's top 3
words, GPT-2's continuation, T5's summary). Do not invent or tidy them; the limitations above should be visible.

## Data handling

Inputs are not stored: only an HMAC-SHA256 hash, the length and the outputs are logged (see README, "Data: what is
logged and what is not").
