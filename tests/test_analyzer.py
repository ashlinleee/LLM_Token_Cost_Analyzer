import pytest

from analyzer.compress import compress
from analyzer.experiment import run
from analyzer.llm import ContextOverflowError, generate
from analyzer.pricing import context_check, estimate_cost, load_models
from analyzer.tokenizer import count_tokens

M = load_models()


def test_token_count_positive():
    assert count_tokens("Hello world") > 0
    assert count_tokens("") == 0


def test_cost_math():
    assert estimate_cost(M["gpt-4o-mini (ref)"], 1_000_000, 1_000_000) == pytest.approx(0.75)


def test_context_check_overflow():
    c = context_check(M["local-mock"], 4000, 200)
    assert not c["fits"] and c["overflow"] == 104


def test_compress_shrinks_and_dedups():
    p = "Please kindly explain tokens. Please kindly explain tokens. Thank you so much."
    assert count_tokens(compress(p)) < count_tokens(p)


def test_overflow_blocked():
    with pytest.raises(ContextOverflowError):
        generate("word " * 5000, 256, 4096)


def test_truncation_flag():
    r = generate("Explain tokens context windows cost latency " * 30, 16, 4096)
    assert r["truncated"] and r["output_tokens"] <= 16


def test_experiment_has_failure_case():
    df = run(output_limits=(64,))
    assert (df.error != "").any()
    assert df.case.nunique() >= 5
