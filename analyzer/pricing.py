"""Model catalogue: context window and list price (USD per 1M tokens).

Prices are ILLUSTRATIVE reference values for cost *estimation* only and must be
verified against the provider's current pricing page before real use.
Edit data/models.csv to update them.
"""
import csv
import os

_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "models.csv")


def load_models() -> dict:
    models = {}
    with open(_PATH, newline="") as f:
        for r in csv.DictReader(f):
            models[r["model"]] = {
                "provider": r["provider"],
                "context_window": int(r["context_window"]),
                "input_per_1m": float(r["input_per_1m"]),
                "output_per_1m": float(r["output_per_1m"]),
            }
    return models


def estimate_cost(model: dict, in_tok: int, out_tok: int) -> float:
    return in_tok / 1e6 * model["input_per_1m"] + out_tok / 1e6 * model["output_per_1m"]


def context_check(model: dict, in_tok: int, max_out: int) -> dict:
    total = in_tok + max_out
    win = model["context_window"]
    return {
        "used": total,
        "window": win,
        "pct": round(100 * total / win, 2),
        "fits": total <= win,
        "overflow": max(0, total - win),
    }
