### How it works
```
Prompt ─► Tokenizer (tiktoken) ─► Context check ─┬─► overflow? ─► BLOCK + advise
                │                                 └─► LLM backend (mock / Ollama) ─► response
                ├─► Compressor (rules) ─► compressed prompt         │
                └─► Pricing table ─► cost estimate   ◄── tokens, latency (time.perf_counter)
                                                    ─► Recommendations + Experiment table
```

### Output labelling
- **Program-computed or measured:** token estimates, context and cost calculations, compression, recommendations, provider usage, and observed latency. Latency is measured and varies between calls; it is not deterministic.
- **LLM / mock generated:** response text only. It is not guaranteed to be correct.

### Responsible AI
- **Privacy:** the mock backend runs offline and the default Ollama endpoint is local. Test data is synthetic. If `OLLAMA_URL` is configured to a remote host, prompts are sent to that endpoint; verify its privacy policy before use.
- **Security:** built-in mock and local backends require no provider credentials. Keep any local configuration private, and review the endpoint before sending prompts. Overflowing requests are blocked before generation.
- **Bias/fairness:** token use varies by language, model, and tokenizer. Fallback estimates may be less reliable for some languages and scripts, so token counts alone are not a fairness measure.
- **Transparency:** prices are illustrative and labelled; the quality score is a keyword proxy, not human judgement.
- **Human oversight:** recommendations are suggestions — a human decides whether to apply them.
- **Context estimate:** the dashboard's selected price/context model can differ from the active inference backend. The application enforces the active backend's context window again before sending a prompt.
