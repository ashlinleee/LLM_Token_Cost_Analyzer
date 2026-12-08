### How it works
```
Prompt ─► Tokenizer (tiktoken) ─► Context check ─┬─► overflow? ─► BLOCK + advise
                │                                 └─► LLM backend (mock / Ollama) ─► response
                ├─► Compressor (rules) ─► compressed prompt         │
                └─► Pricing table ─► cost estimate   ◄── tokens, latency (time.perf_counter)
                                                    ─► Recommendations + Experiment table
```

### Output labelling
- **Deterministic (program-verified):** token counts, context %, cost estimates, latency, compression, recommendations.
- **LLM / mock generated:** response text only. It is not guaranteed to be correct.

### Responsible AI
- **Privacy:** runs fully offline (mock) or on a local model (Ollama). No data leaves the machine. Test data is synthetic.
- **Security:** no paid APIs; any keys belong in `.env` (git-ignored). Overflowing requests are blocked before being sent.
- **Bias/fairness:** the tokenizer is English-centric; non-English text uses more tokens per word, so costs differ across languages.
- **Transparency:** prices are illustrative and labelled; the quality score is a keyword proxy, not human judgement.
- **Human oversight:** recommendations are suggestions — a human decides whether to apply them.
