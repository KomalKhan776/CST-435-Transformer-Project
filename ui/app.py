"""TrioDeck: the customer-facing Streamlit tier for the TrioFormer service (Product 5B).

Three clouds:
  * this app        -> Streamlit Community Cloud (no model code, no SQL writes)
  * TrioFormer API  -> FastAPI on Render (runs BERT, GPT-2, T5 and the hand-written encoder)
  * benchmarks view -> Supabase Postgres (read here with the anon key, written only by FastAPI)

Run locally:  streamlit run app.py   (from the ui/ folder, or double-click run_local.bat)
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import altair as alt
import pandas as pd
import streamlit as st

from triodeck.api_client import (ApiResult, TrioFormerClient, attention_matrix,
                                 fillmask_predictions, text_output)
from triodeck.benchmarks import all_time_summary, fetch_benchmarks, rows_from_api, tidy
from triodeck.config import ConfigError, load_settings

st.set_page_config(page_title="TrioDeck", page_icon="🔺", layout="wide")

SAMPLE = (
    "The learning and development team wants to explain which transformer fits which job. "
    "Encoder models such as BERT read the whole sentence at once, decoder models such as GPT-2 "
    "write text one token at a time, and encoder-decoder models such as T5 turn one text into another. "
    "Each choice has a different cost in latency and compute."
)

WHEN_TO_USE = {
    "concepts": (
        "Use this tab to decide which family you need before you look at outputs. If the task is to "
        "understand or label text you already have, an encoder fits. If the task is to write new text "
        "that continues a prompt, a decoder fits. If the task maps one text to a different text, such as "
        "summarising or translating, an encoder-decoder fits."
    ),
    "encoder": (
        "An encoder block is the building unit of BERT-style models. Reach for an encoder-only stack when "
        "every token may look at every other token and you need a representation of the whole input, for "
        "example for classification, search embeddings or tagging. The heatmap shows exactly that "
        "all-to-all attention, and the toggle shows why order information has to be added explicitly."
    ),
    "bert": (
        "BERT is an encoder-only archetype trained by masking words and predicting them from both sides. "
        "Choose it for understanding tasks with a fixed input: classification, named-entity tagging, "
        "semantic search and fill-in-the-blank. It is fast because it makes one forward pass, but it "
        "cannot write free-form text."
    ),
    "gpt2": (
        "GPT-2 is a decoder-only archetype that predicts the next token from the tokens to its left. "
        "Choose it for open-ended generation: drafting, autocomplete and chat-style continuation. Cost "
        "grows with the number of tokens generated because each new token needs another forward pass, "
        "and the output is fluent but not grounded in facts."
    ),
    "t5": (
        "T5 is an encoder-decoder archetype that frames every task as text in, text out. Choose it when "
        "the output is a transformation of the input: summarisation, translation or rewriting. The "
        "encoder reads the whole paragraph once, then the decoder generates, so it costs more than an "
        "encoder alone but stays anchored to the source text."
    ),
    "compare": (
        "Use the side-by-side view when you are choosing an archetype for a product. Look at whether the "
        "output does the job, then at the server-side latency (what the model costs) and the end-to-end "
        "wait (what the user feels). If an encoder answers the question, it is usually the cheapest "
        "choice; generation costs more per request."
    ),
    "history": (
        "Use the history to make the cost argument with real numbers rather than one lucky request. "
        "Medians over many logged calls show the typical cost of each archetype; a single request can be "
        "distorted by a cold start or a busy server. Pick an archetype only after its median latency fits "
        "your budget."
    ),
}


# --------------------------------------------------------------------------- setup
def get_settings():
    try:
        return load_settings(st.secrets)
    except (ConfigError, FileNotFoundError) as exc:
        st.error(f"TrioDeck is not configured: {exc}")
        st.info("Locally, copy ui/.streamlit/secrets.toml.example to ui/.streamlit/secrets.toml and fill it in. "
                "On Streamlit Cloud, paste the same three lines into App settings → Secrets.")
        st.stop()
    except Exception as exc:  # st.secrets raises its own error type when no secrets file exists
        st.error(f"TrioDeck could not read its secrets: {exc}")
        st.stop()


settings = get_settings()
client = TrioFormerClient(settings.api_base_url, timeout_s=settings.request_timeout_s)


def when_to_use(key: str) -> None:
    with st.container(border=True):
        st.markdown("**When to use this archetype**")
        st.write(WHEN_TO_USE[key])


def show_error(result: ApiResult) -> None:
    """Fail honestly: show the error, never a stand-in result."""
    if result.likely_cold_start:
        st.warning(f"⏳ {result.error}")
    else:
        st.error(result.error)
    st.caption(f"No output is shown because the request failed (waited {result.e2e_ms:,.0f} ms).")


def latency_line(result: ApiResult) -> None:
    data = result.data if isinstance(result.data, dict) else {}
    c1, c2, c3 = st.columns(3)
    c1.metric("Server-side latency_ms (logged by FastAPI)",
              f"{result.server_latency_ms:,.1f} ms" if result.server_latency_ms is not None else "not reported")
    c2.metric("End-to-end wait (measured by this app)", f"{result.e2e_ms:,.0f} ms")
    c3.metric("Gap (network + queue + serialisation)",
              f"{result.e2e_ms - result.server_latency_ms:,.0f} ms" if result.server_latency_ms is not None else "n/a")
    notes = [f"Live result requested at {result.requested_at}"]
    if data.get("cold_start"):
        notes.append(f"cold start: model load took {data.get('load_ms', 0):,.0f} ms (not in latency_ms)")
    if "logged" in data:
        notes.append("logged to Supabase" if data["logged"] else "NOT logged to Supabase")
    if data.get("model"):
        notes.append(f"model: {data['model']}")
    st.caption(" · ".join(notes))


def run_and_store(key: str, fn, *args) -> None:
    """Call the API and keep only the newest result (success or failure) for this tab."""
    with st.spinner("Calling the TrioFormer service on Render… (the first call after a sleep can take up to a minute)"):
        st.session_state[key] = fn(*args)


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🔺 TrioDeck")
    st.caption("Streamlit Cloud → FastAPI on Render → Supabase")
    st.write(f"**API:** `{settings.api_base_url}`")
    if st.button("Check service status", width="stretch"):
        st.session_state["health"] = client.healthz()
        st.session_state["version"] = client.version()
    health = st.session_state.get("health")
    if health is not None:
        if health.ok:
            st.success(f"/healthz: {health.data.get('status', 'ok')} ({health.e2e_ms:,.0f} ms)")
            if isinstance(health.data, dict) and health.data.get("database"):
                st.write(f"Database: `{health.data['database']}`")
            if isinstance(health.data, dict) and health.data.get("models_loaded") is not None:
                st.write("Models loaded: " + (", ".join(health.data["models_loaded"]) or "none yet"))
        else:
            show_error(health)
        ver = st.session_state.get("version")
        if ver is not None and ver.ok:
            with st.expander("/version"):
                st.json(ver.data)
        elif ver is not None:
            st.caption(f"/version failed: {ver.error}")
        st.caption(f"Checked at {health.requested_at}")
    st.divider()
    st.caption("This app holds no model weights and no database write key. "
               "Every inference crosses the network to FastAPI; every write happens on the server.")

st.title("TrioDeck: which transformer fits which job?")
st.write("One paragraph, three archetypes (BERT, GPT-2, T5), their measured latencies, and the history behind them.")

tabs = st.tabs(["Concepts", "My Encoder Block", "BERT — Fill Mask", "GPT-2 — Continue Text",
                "T5 — Summarize", "Compare", "Latency History"])

# --------------------------------------------------------------------------- Concepts
with tabs[0]:
    main, side = st.columns([3, 1])
    with side:
        when_to_use("concepts")
    with main:
        st.subheader("Multi-head attention, derived")
        st.write("Start from a sequence of $n$ token vectors stacked as rows of $X \\in \\mathbb{R}^{n \\times d_{model}}$. "
                 "Each head projects them into queries, keys and values:")
        st.latex(r"Q_i = X W_i^Q,\quad K_i = X W_i^K,\quad V_i = X W_i^V,\qquad W_i^Q, W_i^K \in \mathbb{R}^{d_{model}\times d_k},\; W_i^V \in \mathbb{R}^{d_{model}\times d_v}")
        st.write("Similarity between token $a$ and token $b$ is the dot product $q_a \\cdot k_b$. If the components of "
                 "$q$ and $k$ have mean 0 and variance 1, that dot product has variance $d_k$, so we divide by "
                 "$\\sqrt{d_k}$ to keep the softmax out of its flat, vanishing-gradient region:")
        st.latex(r"\operatorname{Var}(q\cdot k)=\sum_{j=1}^{d_k}\operatorname{Var}(q_j k_j)=d_k \;\Rightarrow\; \operatorname{Var}\!\left(\frac{q\cdot k}{\sqrt{d_k}}\right)=1")
        st.write("A row-wise softmax turns the scores into weights that are positive and sum to 1, and each output is the "
                 "weighted average of the values:")
        st.latex(r"A_i=\operatorname{softmax}\!\left(\frac{Q_i K_i^{\top}}{\sqrt{d_k}} + M\right),\qquad \sum_{b} (A_i)_{ab}=1,\qquad \operatorname{head}_i = A_i V_i")
        st.write("$M$ is a mask: all zeros for an encoder (every token sees every token), and $-\\infty$ above the diagonal "
                 "for a decoder such as GPT-2 (a token sees only its past). Running $h$ heads in parallel lets each one "
                 "learn a different relation, and their outputs are concatenated and projected back:")
        st.latex(r"\operatorname{MultiHead}(X)=\operatorname{Concat}(\operatorname{head}_1,\dots,\operatorname{head}_h)\,W^O,\qquad W^O\in\mathbb{R}^{h d_v\times d_{model}},\quad d_k=d_v=\frac{d_{model}}{h}")
        st.write("A pre-norm encoder block wraps this with residual connections and a position-wise MLP:")
        st.latex(r"X' = X + \operatorname{MultiHead}(\operatorname{LN}(X)),\qquad Y = X' + \operatorname{MLP}(\operatorname{LN}(X'))")
        st.write("Attention by itself treats the input as a set: permuting the rows of $X$ just permutes the rows of the "
                 "output (permutation equivariance). Order has to be injected, which is what positional encodings do.")

        st.subheader("Positional encodings compared")
        st.latex(r"PE_{(pos,\,2i)}=\sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right),\qquad PE_{(pos,\,2i+1)}=\cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)")
        st.latex(r"\text{RoPE: } \tilde q_m = R_{\Theta,m}\, q_m,\;\; \tilde k_n = R_{\Theta,n}\, k_n \;\Rightarrow\; \tilde q_m^{\top}\tilde k_n = q_m^{\top} R_{\Theta,\,n-m}\, k_n")
        st.table(pd.DataFrame({
            "Sinusoidal (fixed)": [
                "Fixed sin/cos waves added to the token embedding",
                "None",
                "Absolute; relative offsets are linear functions of the encoding",
                "Defined for any length, but quality beyond training length is not guaranteed",
                "Original Transformer (2017); the hand-written block here",
            ],
            "Learned (absolute)": [
                "A trainable vector per position added to the embedding",
                "max_len × d_model",
                "Absolute",
                "None: positions past max_len have no vector",
                "BERT (512), GPT-2 (1024)",
            ],
            "Rotary (RoPE)": [
                "Rotates query and key pairs by a position-dependent angle inside attention",
                "None",
                "Relative: the score depends only on n − m",
                "Better than absolute; often extended with scaling tricks",
                "LLaMA, Mistral, GPT-NeoX and most recent LLMs",
            ],
        }, index=["How it works", "Extra parameters", "Position type", "Longer inputs than training",
                  "Used by"]))
        st.caption("T5 uses a fourth option, learned relative position biases added to the attention scores.")

# --------------------------------------------------------------------------- Encoder block
with tabs[1]:
    main, side = st.columns([3, 1])
    with side:
        when_to_use("encoder")
    with main:
        st.subheader("My hand-written encoder block (POST /encoder_attention)")
        st.write("The team's own scaled-dot-product, multi-head attention and pre-norm encoder block runs on Render. "
                 "This tab only draws the attention matrix it returns.")
        enc_text = st.text_input("Short toy input", "the cat sat on the mat", key="enc_text")
        use_pe = st.toggle("Add sinusoidal positional encoding", value=True, key="enc_pe")
        if st.button("Run my encoder block", type="primary", key="enc_btn"):
            run_and_store("enc_result", client.encoder_attention, enc_text, use_pe)
        res: ApiResult | None = st.session_state.get("enc_result")
        if res is not None:
            if not res.ok:
                show_error(res)
            else:
                parsed = attention_matrix(res.data)
                if parsed is None:
                    st.error("The service replied, but without an attention matrix.")
                else:
                    tokens, matrix = parsed
                    labels = [f"{i}:{t}" for i, t in enumerate(tokens)]
                    df = pd.DataFrame([{"query": labels[i], "key": labels[j], "weight": float(w)}
                                       for i, row in enumerate(matrix) for j, w in enumerate(row)])
                    chart = alt.Chart(df).mark_rect().encode(
                        x=alt.X("key:N", sort=labels, title="Key (attended to)"),
                        y=alt.Y("query:N", sort=labels, title="Query (attending)"),
                        color=alt.Color("weight:Q", scale=alt.Scale(scheme="blues"), title="Weight"),
                        tooltip=["query", "key", alt.Tooltip("weight:Q", format=".3f")],
                    ).properties(height=420)
                    pe_used = res.data.get("use_positional_encoding", use_pe) if isinstance(res.data, dict) else use_pe
                    st.altair_chart(chart, width="stretch")
                    row_sums = [round(sum(r), 4) for r in matrix]
                    st.caption(f"Positional encoding: **{'on' if pe_used else 'off'}** · heads averaged · "
                               f"each row sums to 1 (row sums: {min(row_sums)}–{max(row_sums)})")
                    st.info("Try the toggle with a repeated word (e.g. 'the cat saw the cat'). With positional encoding "
                            "off, identical tokens get identical attention rows because the block cannot tell positions apart.")
                latency_line(res)

# --------------------------------------------------------------------------- BERT
with tabs[2]:
    main, side = st.columns([3, 1])
    with side:
        when_to_use("bert")
    with main:
        st.subheader("BERT: fill the [MASK] (POST /bert_fillmask)")
        bert_text = st.text_area("Sentence with one [MASK] token",
                                 "Encoder models are good at [MASK] text they already have.", key="bert_text")
        top_k = st.slider("How many guesses", 1, 10, 5, key="bert_k")
        if st.button("Fill the mask", type="primary", key="bert_btn"):
            run_and_store("bert_result", client.bert_fillmask, bert_text, top_k)
        res = st.session_state.get("bert_result")
        if res is not None:
            if not res.ok:
                show_error(res)
            else:
                preds = fillmask_predictions(res.data)
                if isinstance(res.data, dict) and res.data.get("masked_text"):
                    st.write(f"Masked input: `{res.data['masked_text']}` (hidden word: **{res.data.get('masked_word')}**)")
                if preds:
                    st.dataframe(pd.DataFrame(preds), hide_index=True, width="stretch",
                                 column_config={"score": st.column_config.ProgressColumn(
                                     "score", min_value=0.0, max_value=1.0, format="%.3f")})
                else:
                    st.error("The service replied, but without predictions.")
                latency_line(res)

# --------------------------------------------------------------------------- GPT-2
with tabs[3]:
    main, side = st.columns([3, 1])
    with side:
        when_to_use("gpt2")
    with main:
        st.subheader("GPT-2: continue the text (POST /gpt2_continue)")
        gpt_text = st.text_area("Prompt", "A transformer is a kind of neural network that", key="gpt_text")
        gpt_len = st.slider("New tokens to generate", 5, 100, 40, key="gpt_len")
        if st.button("Continue", type="primary", key="gpt_btn"):
            run_and_store("gpt_result", client.gpt2_continue, gpt_text, gpt_len)
        res = st.session_state.get("gpt_result")
        if res is not None:
            if not res.ok:
                show_error(res)
            else:
                out = text_output(res.data)
                if out is None:
                    st.error("The service replied, but without generated text.")
                else:
                    st.markdown(f"> {gpt_text} **{out}**")
                    st.caption("Bold text is what GPT-2 generated.")
                latency_line(res)

# --------------------------------------------------------------------------- T5
with tabs[4]:
    main, side = st.columns([3, 1])
    with side:
        when_to_use("t5")
    with main:
        st.subheader("T5: summarize (POST /t5_summarize)")
        t5_text = st.text_area("Paragraph to summarize", SAMPLE, height=160, key="t5_text")
        t5_len = st.slider("Maximum summary tokens", 10, 150, 60, key="t5_len")
        if st.button("Summarize", type="primary", key="t5_btn"):
            run_and_store("t5_result", client.t5_summarize, t5_text, t5_len)
        res = st.session_state.get("t5_result")
        if res is not None:
            if not res.ok:
                show_error(res)
            else:
                out = text_output(res.data)
                if out is None:
                    st.error("The service replied, but without a summary.")
                else:
                    st.success(out)
                latency_line(res)

# --------------------------------------------------------------------------- Compare
with tabs[5]:
    main, side = st.columns([3, 1])
    with side:
        when_to_use("compare")
    with main:
        st.subheader("One input, three archetypes")
        st.write("The same paragraph goes to all three endpoints, one after another. BERT gets it with one word masked "
                 "(add your own [MASK] or let the service pick a word).")
        cmp_text = st.text_area("Paragraph", SAMPLE, height=160, key="cmp_text")
        if st.button("Run all three", type="primary", key="cmp_btn"):
            # One after another, not in parallel: the Render service runs one request at a time and keeps
            # only one model in memory, so parallel calls would just queue and inflate each end-to-end wait.
            results = {}
            start = time.perf_counter()
            progress = st.progress(0.0, text="Calling BERT…")
            for i, (name, fn, arg) in enumerate([("BERT", client.bert_fillmask, 5),
                                                 ("GPT-2", client.gpt2_continue, 40),
                                                 ("T5", client.t5_summarize, 60)]):
                progress.progress(i / 3, text=f"Calling {name}… (a model that is not in memory loads first)")
                results[name] = fn(cmp_text, arg)
            progress.empty()
            st.session_state["cmp_result"] = {
                "results": results,
                "total_ms": (time.perf_counter() - start) * 1000,
                "at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
        cmp = st.session_state.get("cmp_result")
        if cmp is not None:
            results = cmp["results"]
            cols = st.columns(3)
            for col, (name, r) in zip(cols, results.items()):
                with col:
                    st.markdown(f"#### {name}")
                    if not r.ok:
                        show_error(r)
                        continue
                    if name == "BERT":
                        preds = fillmask_predictions(r.data)
                        if r.data.get("masked_text"):
                            st.caption(f"Masked word: **{r.data.get('masked_word')}**")
                        for p in preds[:5]:
                            st.write(f"`{p['token']}` · {p['score']:.3f}" if isinstance(p.get("score"), (int, float))
                                     else f"`{p['token']}`")
                        if not preds:
                            st.error("No predictions returned.")
                    else:
                        out = text_output(r.data)
                        st.write(out if out is not None else "⚠️ No text returned.")
                    st.metric("Server-side latency_ms", f"{r.server_latency_ms:,.1f} ms"
                              if r.server_latency_ms is not None else "not reported")
                    st.metric("End-to-end wait", f"{r.e2e_ms:,.0f} ms")
                    if isinstance(r.data, dict) and r.data.get("cold_start"):
                        st.caption(f"Cold start: model load {r.data.get('load_ms', 0):,.0f} ms (excluded from latency_ms)")

            table = pd.DataFrame([{
                "model": name,
                "status": "ok" if r.ok else "failed",
                "server-side latency_ms": round(r.server_latency_ms, 1) if r.server_latency_ms is not None else None,
                "end-to-end wait (ms)": round(r.e2e_ms, 0),
                "gap (ms)": round(r.e2e_ms - r.server_latency_ms, 0) if r.server_latency_ms is not None else None,
                "cold start": bool(r.data.get("cold_start")) if r.ok and isinstance(r.data, dict) else None,
                "model load_ms (not in latency_ms)": r.data.get("load_ms") if r.ok and isinstance(r.data, dict) else None,
            } for name, r in results.items()])
            st.markdown("##### Latency, labelled separately")
            st.dataframe(table, hide_index=True, width="stretch")
            long = table.dropna(subset=["server-side latency_ms"]).melt(id_vars="model", value_vars=["server-side latency_ms", "end-to-end wait (ms)"],
                                       var_name="measure", value_name="ms")
            if not long.empty:
                st.altair_chart(alt.Chart(long).mark_bar().encode(
                    x=alt.X("ms:Q", title="milliseconds"), y=alt.Y("model:N", title=None),
                    color=alt.Color("measure:N", title=None), yOffset="measure:N",
                    tooltip=["model", "measure", alt.Tooltip("ms:Q", format=",.1f")],
                ).properties(height=220), width="stretch")
            st.caption(f"Live results requested at {cmp['at']}. Total wait for all three (called one after another): "
                       f"{cmp['total_ms']:,.0f} ms. **Server-side latency_ms** is the model's inference time measured "
                       "and logged by FastAPI. **End-to-end wait** is measured here, from sending the HTTPS request "
                       "to receiving the reply; it adds network transit, TLS, Render's proxy, queueing and JSON "
                       "serialisation. Neither number includes the hop from your browser to Streamlit. The free Render "
                       "service keeps one model in memory at a time, so in Compare each call usually loads its model "
                       "first (cold start); that load time is shown separately and is not part of latency_ms.")

# --------------------------------------------------------------------------- Latency history
@st.cache_data(ttl=60, show_spinner=False)
def cached_benchmarks(url: str, key: str, view: str):
    result = fetch_benchmarks(url, key, view)
    return result, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


with tabs[6]:
    main, side = st.columns([3, 1])
    with side:
        when_to_use("history")
    with main:
        st.subheader("Latency history (Supabase `benchmarks` view, read with the anon key)")
        if st.button("Refresh now", key="hist_refresh"):
            cached_benchmarks.clear()
        bres, fetched_at = cached_benchmarks(settings.supabase_url, settings.supabase_anon_key,
                                             settings.benchmarks_view)
        if not bres.ok:
            st.error(f"Could not read the benchmarks view: {bres.error}")
        elif bres.frame is None or bres.frame.empty:
            st.info("The benchmarks view is empty. Run a few requests in the other tabs, then refresh.")
        else:
            frame, note = tidy(bres.frame)
            if note:
                st.warning(note)
            if "bucket" in frame.columns and "model" in frame.columns and not frame.empty:
                st.altair_chart(alt.Chart(frame).mark_line(point=True).encode(
                    x=alt.X("bucket:T", title="Time bucket (UTC)"),
                    y=alt.Y("median_latency_ms:Q", title="Median server-side latency (ms)"),
                    color=alt.Color("model:N", title="Model"),
                    tooltip=["model", alt.Tooltip("bucket:T", format="%Y-%m-%d %H:%M"),
                             alt.Tooltip("median_latency_ms:Q", format=",.1f")]
                    + (["n_calls"] if "n_calls" in frame.columns else []),
                ).properties(height=380), width="stretch")
            elif "model" in frame.columns:
                st.altair_chart(alt.Chart(frame).mark_bar().encode(
                    x=alt.X("median_latency_ms:Q", title="Median server-side latency (ms)"),
                    y=alt.Y("model:N", title=None)), width="stretch")
            summary = all_time_summary(bres.frame)
            if summary is not None:
                st.markdown("##### All-time summary per model")
                st.dataframe(summary, hide_index=True, width="stretch")
            with st.expander("Raw rows from the view"):
                st.dataframe(bres.frame, hide_index=True, width="stretch")
            st.caption(f"Read from Supabase at {fetched_at} (re-read at most every 60 s; press Refresh to re-read now) "
                       f"in {bres.e2e_ms:,.0f} ms. These medians include only requests the service logged.")

        with st.expander("Cross-check: the same view through FastAPI (GET /benchmarks)"):
            if st.button("Call GET /benchmarks", key="api_bench_btn"):
                st.session_state["api_bench"] = client.benchmarks()
            ab = st.session_state.get("api_bench")
            if ab is not None:
                if ab.ok:
                    st.dataframe(pd.DataFrame(rows_from_api(ab.data)), hide_index=True, width="stretch")
                    st.caption(f"Live result requested at {ab.requested_at}, waited {ab.e2e_ms:,.0f} ms.")
                else:
                    show_error(ab)
