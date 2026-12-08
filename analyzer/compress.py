"""Rule-based (deterministic) prompt compression + recommendations."""
import re

FILLER = [
    r"\bplease\b", r"\bkindly\b", r"\bi would (really )?like you to\b", r"\bcould you\b",
    r"\bcan you\b", r"\bi want you to\b", r"\bas an ai( language model)?\b",
    r"\bbasically\b", r"\bactually\b", r"\breally\b", r"\bvery\b", r"\bjust\b",
    r"\bin a (very )?detailed (and comprehensive )?(manner|way)\b",
    r"\bmake sure (that )?you\b", r"\bit is important (that|to note that)\b",
    r"\bthank you( so much)?( in advance)?\b", r"\bif possible\b",
]


def compress(prompt: str) -> str:
    out = prompt
    for p in FILLER:
        out = re.sub(p, "", out, flags=re.I)
    # drop exact duplicate sentences
    seen, sents = set(), []
    for s in re.split(r"(?<=[.!?])\s+", out):
        k = re.sub(r"\W+", " ", s).strip().lower()
        if k and k not in seen:
            seen.add(k)
            sents.append(s.strip())
    out = " ".join(sents)
    out = re.sub(r"\s+([,.?!])", r"\1", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def recommend(in_tok: int, out_tok: int, max_out: int, ctx: dict, truncated: bool,
              saved_pct: float) -> list:
    r = []
    if not ctx["fits"]:
        r.append(f"Context overflow by {ctx['overflow']} tokens: chunk/summarise input or use a larger-window model.")
    elif ctx["pct"] > 75:
        r.append(f"Using {ctx['pct']}% of context window: risky, leave headroom (<75%).")
    if saved_pct >= 10:
        r.append(f"Compression saves {saved_pct:.0f}% input tokens: use the compressed prompt.")
    if truncated:
        r.append("Output was truncated at max_tokens: raise the limit slightly or ask for a shorter format.")
    elif max_out > 0 and out_tok < 0.5 * max_out:
        r.append(f"Output used {out_tok}/{max_out} tokens: lower max_tokens to ~{int(out_tok * 1.3) + 10}.")
    if in_tok > 1500:
        r.append("Long input: retrieve only relevant passages (RAG) instead of pasting whole documents.")
    if not r:
        r.append("Prompt and limits look efficient.")
    return r
