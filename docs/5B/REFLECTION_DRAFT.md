# Deployment Reflection: DRAFT to rewrite in your own words

> This is scaffolding, not your submission. The brief says the reflection must be your own work. Replace every
> `[...]` with what you measured (Walkthrough step 6), change the reasoning wherever your experience differed, and
> rewrite the sentences in your own voice. Target 200 to 300 words; this draft is about 260.

**Measurement.** On my deployed stack, the first request after the Render service had been idle took about
[XX] seconds, almost all of it Render starting the container and loading the models; warm requests were far
faster. On a typical Compare run, T5 reported a server-side latency_ms of about 6,002 ms but the app waited
10,103 ms, a gap of 4,101 ms (BERT: 1,805 vs 6,310; GPT-2: 10,908 vs 14,697). About 2.6 to 3.1 s of each gap was the
model being loaded, because the free service keeps only one model in memory and Compare switches models every call;
the remaining 1.2 to 1.6 s is the round trip. latency_ms only times the model's forward passes inside
FastAPI. The end-to-end wait adds the HTTPS round trip from Streamlit Cloud to Render, TLS, Render's proxy, any
queueing behind other requests, tokenisation, JSON serialisation and the database logging the service performs
before it replies.

**Architecture.** Splitting the product across three clouds made failure handling harder: in a single Streamlit
process a model call cannot time out or return HTTP 503, but here every call can, so the interface needs
timeouts and honest error states. The split also made something possible: Streamlit's free tier could not hold
three transformer models, and it never sees a database write key, so the interface can be public while the data
stays protected.

**Worldview.** The number that would have been easiest to hide is the end-to-end wait, especially during a cold
start; showing only latency_ms would make every model look several times faster than a user experiences. I show
both, labelled separately, because the L&D team will use these numbers to recommend tools to others. Proverbs
11:1 calls a false balance an abomination; a dashboard that reports only its flattering measurement would be
exactly that kind of scale.
