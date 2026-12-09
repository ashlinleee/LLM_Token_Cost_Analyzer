# Final Project Report

## LLM Token, Context Window & Cost Analyzer

**Course project:** Major Project 14
**Evaluation date:** 9 December 2026
**Implementation:** Python 3, Streamlit, Pandas, tiktoken, local Ollama (`llama3.2:1b`)
**Data:** Synthetic test prompts written for this project

## Executive summary

This project is a working Streamlit dashboard for estimating prompt tokens, checking context
budgets, comparing prompt variants, measuring local-model latency, recording output truncation,
and making rule-based optimization recommendations. It uses a local Ollama model for real
inference and a deterministic mock backend for offline experiments. No paid model API was used.

The live evaluation ran 30 local-model requests: five representative synthetic tasks, each with
concise, expanded, and rule-compressed prompts, at output limits of 64 and 128 tokens. Seventeen
of 30 responses reached the configured output limit. The mean keyword-coverage proxy was 0.792;
this is a lexical proxy, not a human quality rating. A separate context-guard check confirmed that
an input estimate of 6,501 tokens plus a 2,048-token output budget is blocked before inference
because the total (8,549) exceeds the local model's 8,192-token context window.

## 1. Problem statement and objectives

LLM applications can become slower or more expensive when prompts and generated responses are
unnecessarily long, or when input plus requested output exceeds a model's context window.

The project objectives are to:

1. Explain tokenization and context-window limits in an interactive prototype.
2. Estimate prompt and response token use, context utilization, and provider cost where applicable.
3. Compare concise, expanded, and compressed prompts using controlled test cases.
4. Record response time, truncation, errors, and provider-reported usage when available.
5. Recommend prompt compression, retrieval/chunking, and appropriate output limits.

## 2. Requirements and deliverables

| Requirement | Implementation / evidence |
|---|---|
| Working AI-engineering prototype | Streamlit dashboard with prompt analysis, local Ollama inference, mock fallback, and experiment table |
| Python, Jupyter or Streamlit, Pandas, time measurement | Python 3, Streamlit, Pandas, and `time.perf_counter`; results are presented in the dashboard and CSV tables |
| Fixed representative prompts and long-context examples | Seven synthetic cases in `data/test_cases.json`; the live comparison used TC1–TC5 |
| Model-compatible tokenizer where available | `tiktoken` selects `o200k_base` for supported GPT-4o models; unsupported models use a labelled `cl100k_base` fallback |
| Controlled prompt-length and output-limit tests | 30 live local-model runs: 5 cases × 3 prompt variants × 2 limits (64, 128) |
| Token use, latency, errors, truncation, and cost | Captured in `results/ollama_live_full_matrix.csv`; local charges are zero and reference pricing is explicitly labelled as an estimate |
| Automated tests | 9 tests passed with `python -m pytest -q`; captured in `results/test_evidence.txt` |
| Dashboard, experiment table, recommendations | Streamlit UI and saved CSV result table; deterministic recommendations appear after each run |
| Architecture and data-flow explanation | Section 4 and the architecture diagram below |
| Failure/limitation evidence | Output truncation at 64 tokens and a pre-inference context-overflow guard; TC2 also exposes a quality-proxy limitation |
| Privacy, security, fairness, transparency, and oversight | Section 8 |
| Setup instructions and dependencies | `README.md`, `requirements.txt`, and `.env.example` |
| Screenshots and demonstration | Screenshots are in `docs/screenshots/`; the companion WebM demo is `docs/demo/llm-token-analyzer-demo.webm` |
| Course reflection, future improvement, emerging trend | Section 9 |

## 3. Concepts, dataset, and method

### Tokens and context

A tokenizer converts text into model-specific token IDs. A context window constrains the prompt
and requested completion together:

`estimated input tokens + max output tokens <= context window`

Token counts vary by model and tokenizer. The dashboard uses a model-compatible tiktoken encoding
when known. The local Llama tokenizer is not included in tiktoken's model map, so its dashboard
estimate is labelled `cl100k_base (fallback)`. The live experiment runner records Ollama's
`prompt_eval_count` and `eval_count` when the provider reports them. These provider counts should
not be treated as identical to the dashboard's fallback estimate.

The dashboard's **Price / context as model** selector controls its displayed token estimate,
context utilization, and reference-price calculation. The active inference backend has its own
configured context window, which `generate()` checks again immediately before a request. Selecting
a different estimate model can therefore make the displayed context percentage differ from the
runtime guard; the guard is the final check for whether a request fits the model actually running.

### Synthetic test set

The fixed data set contains seven cases with concise and expanded prompt versions and expected
keywords:

| ID | Task | Purpose |
|---|---|---|
| TC1 | Definition | Explain what an LLM token is |
| TC2 | Summarisation | Summarise a short context-window passage |
| TC3 | Code | Generate a Python word-count function |
| TC4 | Classification | Classify a synthetic customer review |
| TC5 | Extraction | Extract a synthetic person's name and city as JSON |
| TC6 | Long-context stress | Repeat synthetic policy text to test context handling |
| TC7 | Long-context fit | Retrieve a fact from a shorter synthetic policy passage |

All data is synthetic; it contains no confidential or personal user data.

### Live experiment protocol

- Provider/model: local Ollama, `llama3.2:1b`.
- Model digest: `baf6a787fdffd633537aa2eb51cfd54cb93ff08e28040095462bb63daf552878`.
- Requests: five representative tasks (TC1–TC5) × concise / expanded / compressed prompt × output
  limits 64 and 128 = 30 runs.
- Temperature: 0.
- Prompt compression: deterministic rule-based removal of filler and duplicate sentences.
- Timing: wall-clock duration measured around each generation call with `time.perf_counter`.
- Quality measure: expected-keyword coverage from `analyzer/quality.py`; it does not judge
  semantic correctness.
- Cost: the local model has no per-token API charge. The CSV's GPT-4o-mini values are
  counterfactual reference estimates using the prices in `data/models.csv`; no OpenAI request was
  made and no reference estimate was billed.

The older deterministic mock results in `results/experiment_results.csv` and
`results/summary.csv` are retained as offline/fallback evidence only. They are simulated and are
not combined with the live Ollama results.

## 4. Architecture and data flow

```mermaid
flowchart LR
  U[User or synthetic test case] --> T[Model-aware token estimate]
  U --> C[Rule-based prompt compressor]
  C --> T
  T --> G{Context guard}
  G -- overflow --> B[Block before inference and advise]
  G -- fits --> L[Local Ollama or deterministic mock]
  L --> M[Usage, latency, truncation, response]
  M --> P[Cost estimate and keyword proxy]
  P --> D[Dashboard and experiment table]
  D --> R[Compression and output-limit recommendations]
```

| Component | Responsibility |
|---|---|
| `app.py` | Three-tab Streamlit dashboard: prompt analysis, experiments, and responsible-AI notes |
| `analyzer/tokenizer.py` | Model-aware token counting and explicitly labelled fallback |
| `analyzer/pricing.py` | Context windows, reference prices, cost estimates, and context utilization |
| `analyzer/llm.py` | Local Ollama and deterministic mock backends, latency, usage, truncation, and pre-call overflow guard |
| `analyzer/compress.py` | Rule-based prompt compression and actionable recommendations |
| `analyzer/experiment.py` | Fixed-case experiment runner and summary aggregation |
| `analyzer/quality.py` | Expected-keyword coverage proxy |
| `data/test_cases.json` / `data/models.csv` | Synthetic prompt set and model/pricing configuration |

## 5. User workflow and screenshots

1. Choose a sample case or enter a synthetic prompt.
2. Select an output-token limit and review the estimated input tokens, compressed tokens, context
   utilization, and price estimate.
3. Choose the original or compressed prompt and run the local model.
4. Review measured latency, output tokens, generated response, truncation warning, and
   recommendations.
5. Use the Experiments tab to compare the controlled variants and inspect the saved table.
6. Use the About & Responsible AI tab for implementation, privacy, fairness, and oversight notes.

The interface separates program-computed estimates and observed metrics from the orange
LLM-generated response, which is explicitly labelled as unverified. Token counts and cost/context
calculations are deterministic for a fixed input and model catalogue; latency and provider usage
are measured observations and can vary between calls.

### Live dashboard measurements

The screenshots show a real local Ollama run for TC5. In this dashboard state, the local fallback
tokenizer estimated 70 input tokens and 51 compressed tokens (27% fewer), the output limit was
256, context utilization was 3.98%, local estimated API charge was $0.000000, and the response
contained 41 output tokens in 0.93 seconds. The returned JSON included the expected name and city.
This individual UI run is distinct from the 30-run provider-usage matrix below.

![TC5 dashboard token and context metrics](./screenshots/02-live-ollama-metrics.png)

![TC5 local Ollama response, measured latency, and output usage](./screenshots/03-live-ollama-response.png)

### Output-limit failure

TC1 was also run with `max_tokens=64`. The local model returned 64 output tokens and the
application displayed `Output hit max_tokens and was truncated.` It recommends raising the limit
slightly or asking for a shorter format. This is a real observed failure/limitation, not a
simulated response.

![TC1 response truncated at the 64-token output limit with recommendations](./screenshots/06-output-truncated-tc1.png)

### Context-overflow guard

A synthetic custom prompt was measured at 6,501 fallback tokens. With a 2,048-token output
budget, the requested total is 8,549, exceeding the model's 8,192-token window. The application
reported `Blocked before calling the model: Input 6501 + max_output 2048 = 8549 exceeds context
window 8192`, then advised compression, chunking, or retrieval. No inference request was sent for
this case. The screenshot records the dashboard's warning; the exact message and counts were
verified from the live UI.

![Dashboard context-window warning for the synthetic overflow case](./screenshots/04-context-overflow-blocked.png)

## 6. Evaluation results

### Live local-model summary

| Measure | Observed result |
|---|---:|
| Live calls | 30 |
| Cases / variants / output limits | 5 / 3 / 2 |
| Generation errors | 0 / 30 |
| Overall mean input tokens (provider usage) | 69.53 |
| Overall mean output tokens (provider usage) | 71.57 |
| Overall mean latency | 1.539 s |
| Overall keyword-coverage proxy | 0.792 |
| Truncated responses | 17 / 30 (56.7%) |
| Actual local API charges | $0.000000 |
| Counterfactual GPT-4o-mini reference estimate | $0.0016006 total |

### Prompt-variant comparison

Each row aggregates 10 live runs (five cases × two output limits).

| Prompt variant | Mean input tokens | Mean output tokens | Mean latency | Mean keyword proxy | Truncated |
|---|---:|---:|---:|---:|---:|
| Concise | 42.6 | 67.3 | 1.729 s | 0.909 | 5 / 10 |
| Expanded | 93.8 | 75.4 | 1.489 s | 0.834 | 6 / 10 |
| Rule-compressed | 72.2 | 72.0 | 1.398 s | 0.634 | 6 / 10 |

Concise prompts used 54.6% fewer average input tokens than expanded prompts in this set. Their
keyword proxy was higher in this sample, but that does not establish semantic quality or a
general causal advantage. Rule compression reduced mean input tokens by 23.0% versus expanded
prompts, while its keyword proxy was lower (0.634 versus 0.834). In particular, TC5's compressed
variant scored 0.0 on the keyword proxy while its concise and expanded variants scored 1.0.
Compression therefore needs task-specific review rather than blind application.

### Output-limit comparison

| Maximum output | Runs | Mean output tokens | Mean latency | Truncated |
|---:|---:|---:|---:|---:|
| 64 | 15 | 54.07 | 1.379 s | 9 / 15 |
| 128 | 15 | 89.07 | 1.699 s | 8 / 15 |

Increasing the limit from 64 to 128 increased observed mean output length and mean latency and
reduced truncation by one run. Three of five expanded cases still truncated at both limits. These
are observations from one small local-model run set; latency varies between requests and should
not be generalized as a guaranteed performance curve.

The full row-level evidence, including each case, prompt variant, output limit, usage count,
latency, quality proxy, truncation flag, error, and reference estimate, is saved in
`results/ollama_live_full_matrix.csv`. An earlier 10-row expanded-prompt capture with raw response
text is retained in `results/ollama_live_demo_results.csv`.

### Interpretation and recommendations

- Use concise, instruction-first prompts where they preserve the needed task context.
- Treat the compressor as a draft: compare its output with the original prompt, especially for
  extraction and other detail-sensitive tasks.
- Start with a modest output budget based on the expected answer; increase it when a truncation
  warning appears. In the live matrix, TC5's expanded variant returned 41 tokens at both tested
  limits (64 and 128); its concise and compressed variants returned 32 and 28 tokens respectively.
  TC1, TC3, and TC4 each had one or more truncated responses in the tested matrix.
- Keep input plus reserved output comfortably below the context limit. For long documents, retrieve
  relevant passages or chunk the document rather than pasting everything.
- Do not infer semantic correctness from the keyword proxy. Inspect generated answers and verify
  structured output before relying on it.
- Consider local inference “zero API charge,” not “zero cost”: hardware, power, and latency still
  matter. Reference cloud prices are only planning estimates.

## 7. Limitations and known errors

1. The live sample is small: five tasks and two output limits, with no repeated trials for
   confidence intervals.
2. The keyword-coverage score can reward relevant words without proving correctness, relevance, or
   completeness. It can also penalize valid paraphrases.
3. `cl100k_base` is a fallback for the local Llama model, not its native tokenizer. Dashboard
   estimates can differ from Ollama's provider-reported prompt usage.
4. The Analyze tab's displayed context estimate uses the selected Price / context as model; the
   pre-inference guard checks the active backend's context window. These values can differ when
   different models are selected.
5. The rule-based compressor can remove useful repetition or task-specific detail; the TC5
   compressed result is evidence of this risk.
6. Ollama's response may be incorrect or incomplete. TC2's live expanded response asked for text
   even though the synthetic passage was present; human review is necessary.
7. The 30-run live matrix tested concise, expanded, and compressed variants on TC1–TC5 only.
   TC6/TC7 long-context cases remain in the dataset, and mock-backend results are not evidence of
   live-model quality.
8. Pricing values can change. No paid provider request was made; all cloud-price figures are
   counterfactual estimates.

## 8. Responsible-AI statement

- **Privacy:** Evaluation content is synthetic. The live evaluation used the default local Ollama
  endpoint and no prompt was sent to an external paid provider. If `OLLAMA_URL` is changed to a
  remote host, prompts are sent to that configured endpoint; assess its privacy practices first.
- **Security:** No API keys or credentials are required for local inference. `.env` is ignored by
  Git and `.env.example` contains configuration names only. Context overflow is blocked before
  inference.
- **Fairness:** Token counts vary with language, model, and tokenizer. Fallback estimates may be
  less reliable for some languages and scripts; token counts alone are not a fairness assessment.
- **Transparency:** The interface distinguishes deterministic metrics from generated text,
  labels fallback tokenization, and marks cloud pricing as illustrative.
- **Reliability:** Model output is not guaranteed fact. The user must verify answers, especially
  extraction, classification, or other consequential results.
- **Human oversight:** Compression, output-limit, retrieval, and cost recommendations are
  advisory. A person decides whether to apply them and validates the resulting answer.
- **Misuse:** This prototype analyzes prompts and responses; it does not execute external actions.

## 9. Course reflection, future improvement, and emerging trends

### Course reflection

This project made the relationship between tokenization, context limits, prompt design, and
inference cost concrete. A longer prompt does not automatically produce a better answer, and a
shorter answer can be truncated if the output budget is too small. The experiments also showed
that a deterministic keyword score is useful for quick checks but cannot replace human or
semantic evaluation. Local models avoid per-call provider charges, but still have measurable
latency and can return incomplete or incorrect answers. Retrieval and chunking are practical
alternatives when relevant evidence is buried in a long context.

### Future improvement: Evidence-Grounded Quality Evaluation

Replace the keyword-only proxy with human-reviewed examples plus an embedding-similarity or
LLM-as-judge evaluation protocol, and validate compressed prompts against task-specific
requirements. Add repeated runs and confidence intervals, and use each model's native tokenizer
and provider usage fields wherever available.

### Emerging trend: Prompt Caching and Long-Context Models

Prompt caching can reduce repeated-input cost and latency, while larger context windows make it
possible to include more material. Neither trend removes the need to select relevant evidence:
large contexts can still increase latency, cost, and distraction. Retrieval-augmented generation
and careful context budgeting remain useful.

## 10. Run instructions and project artifacts

1. Install Ollama and download `llama3.2:1b`; start the local Ollama service.
2. Create and activate a Python 3 virtual environment.
3. Install dependencies with `pip install -r requirements.txt`.
4. Run `streamlit run app.py`.
5. Run checks with `python -m pytest -q`; run the offline experiment with
   `python -m analyzer.experiment`.

The source code, synthetic test cases, model catalogue, README, test suite, CSV experiment
evidence, screenshots, and companion demo are included with the project submission. No individual
contribution statement is included.

## References

- OpenAI, `tiktoken`: <https://github.com/openai/tiktoken>
- Streamlit documentation: <https://docs.streamlit.io/>
- Ollama: <https://ollama.com/>
- Pandas documentation: <https://pandas.pydata.org/docs/>
- Model context and illustrative prices: `data/models.csv` (verify provider prices before use)
