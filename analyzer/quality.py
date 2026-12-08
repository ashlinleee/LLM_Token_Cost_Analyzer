"""Deterministic quality proxy: share of expected keywords found in the response."""


def keyword_score(response: str, keywords: list) -> float:
    if not keywords:
        return float("nan")
    low = response.lower()
    return round(sum(k.lower() in low for k in keywords) / len(keywords), 2)
