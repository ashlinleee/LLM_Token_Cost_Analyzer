"""Controlled experiment runner: each test case x {concise, expanded, compressed} x output limits."""
import json
import os

import pandas as pd

from .compress import compress
from .llm import ContextOverflowError, generate
from .pricing import estimate_cost, load_models
from .quality import keyword_score
from .tokenizer import count_tokens

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "test_cases.json")


def load_cases() -> list:
    with open(DATA) as f:
        cases = json.load(f)
    for c in cases:  # long-context cases are built by repeating a passage
        if "repeat" in c:
            c["expanded"] = c["expanded"] + " " + (c["context"] + " ") * c["repeat"]
    return cases


def run(model_name="local-mock", backend="mock", output_limits=(64, 256), price_model=None):
    models = load_models()
    m = models[model_name]
    pm = models[price_model] if price_model else m  # price as if on another provider
    rows = []
    for c in load_cases():
        variants = {"concise": c["concise"], "expanded": c["expanded"],
                    "compressed": compress(c["expanded"])}
        for vname, prompt in variants.items():
            for lim in output_limits:
                row = {"case": c["id"], "category": c["category"], "variant": vname,
                       "max_tokens": lim, "prompt_tokens_est": count_tokens(prompt, model_name)}
                try:
                    r = generate(prompt, lim, m["context_window"], backend)
                    row.update(input_tokens=r["input_tokens"], output_tokens=r["output_tokens"],
                               latency_s=r["latency_s"], truncated=r["truncated"],
                               quality=keyword_score(r["response"], c["keywords"]),
                               cost_usd=round(estimate_cost(pm, r["input_tokens"], r["output_tokens"]), 7),
                               error="", source=r["source"])
                except ContextOverflowError as e:
                    row.update(input_tokens=row["prompt_tokens_est"], output_tokens=0, latency_s=0,
                               truncated=False, quality=0.0, cost_usd=0.0,
                               error="CONTEXT_OVERFLOW: " + str(e), source="blocked before call")
                rows.append(row)
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df.error == ""]
    return ok.groupby("variant").agg(
        runs=("case", "count"), avg_input_tokens=("input_tokens", "mean"),
        avg_output_tokens=("output_tokens", "mean"), avg_latency_s=("latency_s", "mean"),
        avg_quality=("quality", "mean"), truncation_rate=("truncated", "mean"),
        total_cost_usd=("cost_usd", "sum")).round(4).reset_index()


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "results")
    from .llm import ollama_available
    use_ollama = ollama_available()
    print("Backend:", "ollama" if use_ollama else "mock (Ollama not reachable)")
    df = run("llama3.2:1b (Ollama)" if use_ollama else "local-mock",
             "ollama" if use_ollama else "mock", price_model="gpt-4o-mini (ref)")
    df.to_csv(os.path.join(out, "experiment_results.csv"), index=False)
    s = summary(df)
    s.to_csv(os.path.join(out, "summary.csv"), index=False)
    print(s.to_string(index=False))
    print("\nErrors:\n", df[df.error != ""][["case", "variant", "max_tokens", "error"]].to_string(index=False))
