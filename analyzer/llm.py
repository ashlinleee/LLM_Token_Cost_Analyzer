"""LLM backends. Free only: a deterministic mock layer, or a local Ollama server.

Every response is LLM/mock GENERATED. Token counts, latency, cost and context
checks are computed DETERMINISTICALLY by this program.
"""
import json
import os
import time
import urllib.request

from .tokenizer import count_tokens, truncate_to_tokens

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")


class ContextOverflowError(Exception):
    pass


def _mock_generate(prompt: str, max_tokens: int):
    """Deterministic stand-in: answer length grows with prompt length, latency ~ tokens."""
    model_name = "local-mock"
    in_tok = count_tokens(prompt, model_name)
    words = [w.strip(".,:;?!()") for w in prompt.split() if len(w) > 3]
    seen, key = set(), []
    for w in words:
        lw = w.lower()
        if lw not in seen:
            seen.add(lw)
            key.append(w)
    desired = min(60 + in_tok // 2, 900)  # verbose prompts -> verbose answers
    body = "Mock answer covering: " + ", ".join(key) + ". "
    while count_tokens(body, model_name) < desired:
        body += "This elaborates on " + ", ".join(key[:8]) + ". "
    full_tok = count_tokens(body, model_name)
    text = truncate_to_tokens(body, max_tokens, model_name)
    out_tok = count_tokens(text, model_name)
    time.sleep(0.0004 * in_tok + 0.004 * out_tok)  # simulated prefill + decode
    return text, in_tok, out_tok, full_tok > max_tokens


def _ollama_generate(prompt: str, max_tokens: int):
    payload = json.dumps({
        "model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0},
    }).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", payload,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    out_tok = d.get("eval_count", count_tokens(d.get("response", ""), OLLAMA_MODEL))
    return (d.get("response", ""), d.get("prompt_eval_count", count_tokens(prompt, OLLAMA_MODEL)),
            out_tok, d.get("done_reason") == "length")


def ollama_available() -> bool:
    try:
        urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=1)
        return True
    except Exception:
        return False


def generate(prompt: str, max_tokens: int, context_window: int, backend: str = "mock") -> dict:
    """Run one call. Raises ContextOverflowError before calling if input+output won't fit."""
    model_name = OLLAMA_MODEL if backend == "ollama" else "local-mock"
    in_est = count_tokens(prompt, model_name)
    if in_est + max_tokens > context_window:
        raise ContextOverflowError(
            f"Input {in_est} + max_output {max_tokens} = {in_est + max_tokens} "
            f"exceeds context window {context_window}")
    t0 = time.perf_counter()
    fn = _ollama_generate if backend == "ollama" else _mock_generate
    text, in_tok, out_tok, truncated = fn(prompt, max_tokens)
    return {
        "response": text, "input_tokens": in_tok, "output_tokens": out_tok,
        "truncated": truncated, "latency_s": round(time.perf_counter() - t0, 3),
        "source": "Ollama " + OLLAMA_MODEL if backend == "ollama" else "mock layer",
    }
