# LLM Token, Context Window & Cost Analyzer (Major Project 14)

A Streamlit dashboard that counts tokens, checks context-window limits, estimates API cost,
compresses prompts, and runs controlled experiments comparing **concise vs expanded vs compressed**
prompts across different output limits (latency, quality, truncation, cost).

No paid APIs: the LLM is a free **local Ollama** model (`llama3.2:1b`). A deterministic **mock layer** is used only as a fallback when Ollama isn't running.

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
Change the model via `OLLAMA_MODEL` in `.env`.

Run tests / experiments from the CLI:
```bash
python -m pytest -q
python -m analyzer.experiment     # writes results/experiment_results.csv and summary.csv
```

## Project structure
```
app.py                    Streamlit UI (3 tabs: Analyze, Experiments, About)
analyzer/tokenizer.py     tiktoken cl100k_base (fallback: chars/4)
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
| Tokenizer | tiktoken `cl100k_base` (OpenAI GPT-4 family) |
| Generation backends | Mock layer (deterministic) · Ollama `llama3.2:1b`, temperature 0 |
| Prompt versions | v1 concise, v1 expanded, v1 compressed (rule-based from expanded) |
| Prices | Illustrative, in `data/models.csv` — verify before use |
| Secrets | None needed; `.env` is git-ignored |

## Labelling
🟦 Deterministic: tokens, cost, context %, latency, compression, recommendations.
🟧 Generated (mock/LLM): response text only — not guaranteed correct.
