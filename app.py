"""Streamlit dashboard: LLM Token, Context Window and Cost Analyzer."""
import os

import pandas as pd
import streamlit as st

from analyzer.compress import compress, recommend
from analyzer.experiment import load_cases, run, summary
from analyzer.llm import ContextOverflowError, generate, ollama_available
from analyzer.pricing import context_check, estimate_cost, load_models
from analyzer.tokenizer import count_tokens, tokenizer_name

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

st.set_page_config(page_title="LLM Token & Cost Analyzer", page_icon="🧮", layout="wide")
MODELS = load_models()

# ---------- sidebar ----------
st.sidebar.title("Settings")
OLLAMA_UP = ollama_available()
backend = st.sidebar.radio("Backend", ["ollama", "mock"], index=0 if OLLAMA_UP else 1,
                           help="ollama = free local LLM (primary); mock = deterministic offline fallback")
if not OLLAMA_UP:
    st.sidebar.warning("Ollama not reachable at OLLAMA_URL. Run `ollama serve` and "
                       "`ollama pull llama3.2:1b`, then reload. Using mock fallback.")
run_model = "llama3.2:1b (Ollama)" if backend == "ollama" else "local-mock"
price_model = st.sidebar.selectbox("Price / context as model", list(MODELS), index=2)
st.sidebar.caption(f"Tokenizer for {price_model}: **{tokenizer_name(price_model)}**")
st.sidebar.caption(f"Runs on: **{run_model}** (window {MODELS[run_model]['context_window']:,})")
st.sidebar.info("Prices are illustrative reference values — verify on provider pages before relying on them.")

st.title("🧮 LLM Token, Context Window & Cost Analyzer")
st.caption("🟦 Program-computed estimates and measured metrics: tokens, cost, context %, "
           "compression, latency. 🟧 LLM/mock generated: response text only.")

tab1, tab2, tab3 = st.tabs(["Analyze a prompt", "Experiments", "About & Responsible AI"])

# ---------- tab 1 ----------
with tab1:
    cases = {c["id"] + " – " + c["category"]: c for c in load_cases()}
    pick = st.selectbox("Load a sample (or type your own)", ["(custom)"] + list(cases))
    default = cases[pick]["expanded"] if pick != "(custom)" else ""
    prompt = st.text_area("Prompt", default, height=160, key="p_" + pick)
    max_out = st.slider("Max output tokens", 16, 2048, 256, 16)

    if prompt:
        pm = MODELS[price_model]
        comp = compress(prompt)
        t_in, t_comp = count_tokens(prompt, price_model), count_tokens(comp, price_model)
        saved = 100 * (t_in - t_comp) / t_in if t_in else 0
        ctx = context_check(pm, t_in, max_out)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Input tokens", t_in)
        c2.metric("Compressed tokens", t_comp, f"-{saved:.0f}%", delta_color="inverse")
        c3.metric("Max est. cost / call", f"${estimate_cost(pm, t_in, max_out):.6f}")
        c4.metric("Context used", f"{ctx['pct']}%")
        st.progress(min(ctx["pct"] / 100, 1.0))
        if not ctx["fits"]:
            st.error(f"⚠️ Exceeds {price_model} window ({ctx['window']:,}) by {ctx['overflow']:,} tokens.")

        with st.expander("Compressed prompt (rule-based)"):
            st.write(comp)

        use = st.radio("Send which version?", ["original", "compressed"], horizontal=True)
        if st.button("▶ Run", type="primary"):
            p = prompt if use == "original" else comp
            try:
                r = generate(p, max_out, MODELS[run_model]["context_window"], backend)
                a, b, c = st.columns(3)
                a.metric("Latency", f"{r['latency_s']} s")
                b.metric("Output tokens", r["output_tokens"])
                c.metric("Actual est. cost", f"${estimate_cost(pm, r['input_tokens'], r['output_tokens']):.6f}")
                st.markdown(f"**🟧 Generated response** ({r['source']} — not verified, may be wrong):")
                st.info(r["response"] or "(empty)")
                if r["truncated"]:
                    st.warning("Output hit max_tokens and was truncated.")
                st.subheader("Recommendations")
                for rec in recommend(r["input_tokens"], r["output_tokens"], max_out, ctx, r["truncated"], saved):
                    st.write("• " + rec)
            except ContextOverflowError as e:
                st.error(f"Blocked before calling the model: {e}")
                st.write("• Use the compressed prompt, chunk the input, or retrieve only relevant passages.")
            except Exception as e:
                st.error(f"Backend error: {e}. Is Ollama running? Switch to the mock backend.")

# ---------- tab 2 ----------
with tab2:
    st.write("Runs every test case × {concise, expanded, compressed} × output limits.")
    limits = st.multiselect("Output limits", [32, 64, 128, 256, 512], [64, 256])
    if st.button("Run experiments", type="primary"):
        with st.spinner("Running…"):
            st.session_state.df = run(run_model, backend, tuple(sorted(limits)), price_model)
    if "df" not in st.session_state and os.path.exists("results/experiment_results.csv"):
        st.session_state.df = pd.read_csv("results/experiment_results.csv").fillna({"error": ""})
    if "df" in st.session_state:
        df = st.session_state.df
        s = summary(df)
        st.subheader("Summary by prompt variant")
        st.dataframe(s, width="stretch", hide_index=True)
        ok = df[df.error == ""]
        c1, c2 = st.columns(2)
        c1.caption("Avg input tokens per case")
        c1.bar_chart(ok.pivot_table(index="case", columns="variant", values="input_tokens"))
        c2.caption("Avg latency (s) per case")
        c2.bar_chart(ok.pivot_table(index="case", columns="variant", values="latency_s"))
        c3, c4 = st.columns(2)
        c3.caption("Quality (keyword coverage) per case")
        c3.bar_chart(ok.pivot_table(index="case", columns="variant", values="quality"))
        c4.caption("Cost (USD) per case")
        c4.bar_chart(ok.pivot_table(index="case", columns="variant", values="cost_usd"))
        errs = df[df.error != ""]
        if len(errs):
            st.subheader("❌ Failure cases (handled)")
            st.dataframe(errs[["case", "variant", "max_tokens", "error"]], hide_index=True, width="stretch")
        st.subheader("Full experiment table")
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button("Download CSV", df.to_csv(index=False), "experiment_results.csv")

        st.subheader("Optimization recommendations")
        e, cpr = s.set_index("variant").loc["expanded"], s.set_index("variant").loc["compressed"]
        st.write(f"• Compression cut avg input tokens {e.avg_input_tokens:.0f} → {cpr.avg_input_tokens:.0f} "
                 f"({100 * (1 - cpr.avg_input_tokens / e.avg_input_tokens):.0f}% less) with quality "
                 f"{e.avg_quality:.2f} → {cpr.avg_quality:.2f}.")
        st.write("• Write concise, instruction-first prompts; remove politeness filler and repeated sentences.")
        st.write("• Set max_tokens to ~1.3× the typical answer length; raise it only where truncation appears.")
        st.write("• For long documents, chunk or retrieve relevant passages; keep usage under ~75% of the window.")

# ---------- tab 3 ----------
with tab3:
    st.markdown(open("docs/about.md").read())
