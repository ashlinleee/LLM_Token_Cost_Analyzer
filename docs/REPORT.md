# Final Report — LLM Token, Context Window and Cost Analyzer

**Student:** Ashlin · **Project:** Major Project 14

## 1. Problem statement
LLM applications become slow or expensive when prompts and responses are unnecessarily long or exceed the model's context window.

## 2. Objectives
1. Understand tokens and context-window limits.
2. Estimate input/output token use and API cost.
3. Compare latency and output quality for concise vs expanded prompts.
4. Recommend prompt compression and sensible output limits.

## 3. Methodology
1. **Fixed test set:** 7 synthetic prompts (`data/test_cases.json`) — definition, summarisation, code, classification, extraction and two long-context cases (one built to overflow a 4,096-token window). Each has a *concise* and an *expanded* version plus expected keywords.
2. **Tokenizer:** tiktoken `cl100k_base`; falls back to a chars/4 heuristic if unavailable.
3. **Controlled runs:** every case × {concise, expanded, compressed} × output limits {64, 256}. Temperature 0 (Ollama) / deterministic mock.
4. **Recorded:** input/output tokens, latency (`time.perf_counter`), truncation flag, context-overflow errors, estimated cost (priced as gpt-4o-mini reference rates), keyword-coverage quality.
5. **Optimisation:** rule-based compressor (removes filler phrases and duplicate sentences) and rule-based recommendations.

## 4. Architecture & data flow
See README diagram. Prompt → tokenizer → context check (overflow is **blocked before the call**) → backend (mock / Ollama) → metrics → cost + quality → dashboard and recommendations.

| Component | Role |
|---|---|
| `tokenizer.py` | Token counts and truncation |
| `pricing.py` | Context windows, prices, cost and context % |
| `llm.py` | Backends, timing, overflow guard |
| `compress.py` | Prompt compression, recommendations |
| `experiment.py` | Experiment runner, summary table |
| `app.py` | Streamlit UI |

## 5. Results (mock backend, `results/summary.csv`)
| Variant | Avg input tok | Avg output tok | Avg latency (s) | Avg quality | Truncation rate | Total cost (USD) |
|---|---|---|---|---|---|---|
| concise | 18.7 | 71.0 | 0.29 | 0.83 | 0.50 | 0.0006 |
| expanded | 290.7 | 99.4 | 0.51 | 0.92 | 0.58 | 0.0012 |
| compressed | 62.9 | 83.5 | 0.36 | 0.93 | 0.50 | 0.0008 |

Key findings:
- Compression cut average input tokens by **~78%** vs expanded, with no loss in keyword quality.
- Expanded prompts produced longer outputs and **~75% higher latency** than concise ones.
- Concise prompts were cheapest but dropped quality on TC1 (0.33): too-terse prompts can omit expected content.
- **Failure case:** TC6-expanded (6,238 tokens) exceeds the 4,096 window → blocked with `CONTEXT_OVERFLOW` instead of failing at the API. Compression removed the repeated passage and brought it down to 78 tokens.
- **Truncation:** at max_tokens=64 most outputs truncate; TC7-expanded truncated even at 256.

## 6. Recommendations
- Write instruction-first prompts; remove filler and repeated context.
- Set max_tokens ≈ 1.3× typical answer length; raise only where truncation is flagged.
- Keep input + output under ~75% of the context window; chunk or use retrieval for long documents.

## 7. Limitations
- The mock layer simulates latency and length; real numbers need the Ollama backend.
- Quality is a keyword-coverage proxy, not human or semantic evaluation.
- `cl100k_base` is exact for OpenAI models only; others (Llama, Claude, Gemini) tokenise differently.
- Prices are illustrative and change over time.
- Duplicate-sentence removal can delete legitimately repeated content.

**Improvement with more time:** LLM-as-judge or embedding-similarity quality scoring, and per-model tokenizers.
**Emerging trend:** prompt caching and very long (1M-token) context windows change the cost/latency trade-off.

## 8. Responsible-AI statement
- **Privacy:** synthetic data only; mock and Ollama run locally, nothing is sent to external services.
- **Bias:** English-centric tokenizers charge more tokens for many other languages, so cost is unequal across languages.
- **Misuse:** the tool only analyses prompts; it doesn't execute actions.
- **Transparency:** UI labels deterministic metrics vs generated text; prices are marked illustrative.
- **Human oversight:** recommendations are advisory; the user decides.

## 9. Dataset
Synthetic, written for this project (no licence restrictions). The policy text in TC6/TC7 is fictional.

## 10. Individual contribution statement
*(Fill in.)* Describe your own work here and note any AI-assisted help, as allowed by course policy.

## 11. References
- OpenAI tiktoken — https://github.com/openai/tiktoken
- Streamlit docs — https://docs.streamlit.io
- Ollama — https://ollama.com
- Provider pricing pages (OpenAI, Anthropic, Google) for current rates.
