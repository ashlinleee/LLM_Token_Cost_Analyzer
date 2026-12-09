# LLM Token, Context Window & Cost Analyzer (Major Project 14)

A Streamlit dashboard that counts tokens, checks context-window limits, estimates API cost,
compresses prompts, and runs controlled experiments comparing **concise vs expanded vs compressed**
prompts across different output limits (latency, quality, truncation, cost).

No paid provider API is required: the default live backend is a local Ollama model (`llama3.2:1b`). The sidebar also lets you select a deterministic mock backend for offline use; the app selects it automatically if Ollama is unavailable.

## Setup
```bash
# 1. Ollama (LLM)
brew install ollama            # or download from https://ollama.com
ollama serve &                 # starts http://localhost:11434
ollama pull llama3.2:1b

# 2. App
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # optional, only for Ollama settings
streamlit run app.py          # opens http://localhost:8501
```
The app auto-detects Ollama and selects it by default; if unreachable it warns and falls back to mock.
Change the model or endpoint via `OLLAMA_MODEL` and `OLLAMA_URL` in `.env`. The default endpoint is local; if you configure a remote endpoint, prompts are sent to that host.

Run tests / experiments from the CLI:
```bash
python -m pytest -q
python -m analyzer.experiment     # writes results/experiment_results.csv and summary.csv
```

## Project structure
```
app.py                    Streamlit UI (3 tabs: Analyze, Experiments, About)
analyzer/tokenizer.py     model-aware tiktoken (fallback: cl100k_base or chars/4)
analyzer/pricing.py       model table, cost estimate, context-window check
analyzer/llm.py           mock + Ollama backends, latency timing, overflow guard
analyzer/compress.py      rule-based prompt compression + recommendations
analyzer/quality.py       keyword-coverage quality proxy
analyzer/experiment.py    controlled experiment runner + summary
data/test_cases.json      7 synthetic test cases (incl. 2 long-context)
data/models.csv           context windows + illustrative prices (edit to update)
results/                  experiment table, summary, test evidence
docs/REPORT.md            final report
```

## Architecture
```mermaid
flowchart LR
  U[User / Test cases] --> T[Tokenizer]
  T --> C{Context check}
  C -- overflow --> B[Block + recommend chunk/compress]
  C -- fits --> L[LLM backend: mock / Ollama]
  U --> P[Compressor] --> T
  L --> M[Metrics: tokens, latency, truncation]
  M --> $[Cost estimator] --> D[Dashboard + experiment table]
  M --> Q[Quality proxy] --> D
  D --> R[Recommendations]
```

## Model / config notes
| Item | Value |
|---|---|
| Tokenizer | Model-compatible tiktoken encoding when supported (for example, `o200k_base` for GPT-4o); otherwise a labelled `cl100k_base` or chars/4 fallback |
| Generation backends | Mock layer (deterministic) · Ollama `llama3.2:1b`, temperature 0 |
| Prompt variants | Concise and expanded text are stored in `data/test_cases.json`; compressed text is derived from expanded at runtime |
| Prices | Illustrative, in `data/models.csv` — verify before use |
| Secrets | None needed; `.env` is git-ignored |

The **Price / context as model** selector controls the dashboard's token, context, and reference-price estimates. The active backend's configured context window is checked again immediately before generation.

## Labelling
🟦 Program-computed estimates and measured metrics: token estimates, cost/context calculations, compression, recommendations, and observed latency.
🟧 Generated (mock/LLM): response text only — not guaranteed correct.

## Final submission artifacts
- [Final submission PDF](docs/LLM_Token_Cost_Analyzer_Final_Submission.pdf)
- [Legacy PDF filename](docs/LLM-Token-Cost-Analyzer.pdf) (identical copy of the final submission)
- [Detailed project report](docs/REPORT.md)
- [30-run live Ollama evaluation matrix](results/ollama_live_full_matrix.csv)
- [Dashboard screenshots](docs/screenshots/)
- [Demonstration recording](docs/demo/llm-token-analyzer-demo.webm)
