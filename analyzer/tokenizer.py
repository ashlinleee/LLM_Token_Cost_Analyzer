"""Model-aware token counting with an explicitly labelled approximation fallback."""
import math
from functools import lru_cache

try:
    import tiktoken
except ImportError:  # optional dependency
    tiktoken = None


_DEFAULT_ENCODING = "cl100k_base"
_MODEL_ENCODINGS = {
    "gpt-4o": "o200k_base",
    "gpt-4o-mini": "o200k_base",
}


def _canonical_model_name(model_name: str | None) -> str:
    if not model_name:
        return ""
    name = model_name.strip()
    for suffix in (" (ref)", " (Ollama)"):
        if name.lower().endswith(suffix.lower()):
            return name[:-len(suffix)].strip()
    return name


@lru_cache(maxsize=32)
def _encoding_for_model(model_name: str | None):
    if tiktoken is None:
        return None, False

    canonical_name = _canonical_model_name(model_name)
    if canonical_name:
        encoding_name = _MODEL_ENCODINGS.get(canonical_name.lower())
        if encoding_name:
            try:
                return tiktoken.get_encoding(encoding_name), True
            except ValueError:
                pass
        try:
            return tiktoken.encoding_for_model(canonical_name), True
        except KeyError:
            return tiktoken.get_encoding(_DEFAULT_ENCODING), False
    return tiktoken.get_encoding(_DEFAULT_ENCODING), False


def tokenizer_name(model_name: str | None = None) -> str:
    if tiktoken is None:
        return "heuristic (chars/4; tiktoken unavailable)"
    encoding, model_specific = _encoding_for_model(model_name)
    if model_specific:
        return f"tiktoken {encoding.name} (model-compatible)"
    if model_name:
        return f"tiktoken {encoding.name} (fallback)"
    return f"tiktoken {encoding.name}"


def count_tokens(text: str, model_name: str | None = None) -> int:
    if not text:
        return 0
    encoding, _ = _encoding_for_model(model_name)
    if encoding:
        return len(encoding.encode(text))
    return math.ceil(len(text) / 4)


def truncate_to_tokens(text: str, max_tokens: int, model_name: str | None = None) -> str:
    if max_tokens <= 0:
        return ""
    encoding, _ = _encoding_for_model(model_name)
    if encoding:
        ids = encoding.encode(text)
        return encoding.decode(ids[:max_tokens])
    return text[: max_tokens * 4]
