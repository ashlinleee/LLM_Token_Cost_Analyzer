"""Token counting. Uses tiktoken (OpenAI BPE) when available, else a ~4 chars/token heuristic."""
import math

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # offline / not installed
    _ENC = None


def tokenizer_name() -> str:
    return "tiktoken cl100k_base" if _ENC else "heuristic (chars/4)"


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENC:
        return len(_ENC.encode(text))
    return math.ceil(len(text) / 4)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    if _ENC:
        ids = _ENC.encode(text)
        return _ENC.decode(ids[:max_tokens])
    return text[: max_tokens * 4]
