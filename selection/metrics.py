"""Selection-rule metrics (Sec. 4.6): thrashing rate, regret-to-oracle, headroom, Pareto."""

from __future__ import annotations

import numpy as np


def thrashing_rate(selector) -> float:
    """Tier switches per slot."""
    return selector.thrashing_rate()


def regret_to_oracle(chosen_utils: list, oracle_utils: list) -> float:
    """Per-episode mean shortfall of the chosen rule against the per-slot oracle."""
    return float(np.mean(np.asarray(oracle_utils) - np.asarray(chosen_utils)))


def headroom(rule_utils: list, baseline_util: float, oracle_utils: list) -> float:
    """Fraction of the oracle improvement over baseline recovered by the rule."""
    oracle_gain = float(np.mean(oracle_utils)) - baseline_util
    rule_gain = float(np.mean(rule_utils)) - baseline_util
    if abs(oracle_gain) < 1e-9:
        return float("nan")
    return rule_gain / oracle_gain


def pareto_point(rule_name: str, mean_utility: float, mean_latency_ms: float) -> dict:
    return {"rule": rule_name, "utility": float(mean_utility), "latency_ms": float(mean_latency_ms)}
