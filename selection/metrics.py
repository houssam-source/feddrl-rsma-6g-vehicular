"""Selection-rule metrics (Sec. 4.6): thrashing rate, regret-to-oracle, headroom, Pareto.

Headroom (spec): (U_rule - U_baseline) / (U_oracle - U_baseline) per episode, CLAMPED to
[0, 1] with the clamp noted; absolute Delta-U is always reported alongside (small
freshness denominators make ratios unstable). Values above 100% or below 0% indicate a
bug, not a result — the clamp enforces this invariant.
"""

from __future__ import annotations

import numpy as np


def thrashing_rate(selector) -> float:
    return selector.thrashing_rate()


def regret_to_oracle(chosen_utils, oracle_utils) -> float:
    return float(np.mean(np.asarray(oracle_utils) - np.asarray(chosen_utils)))


def headroom(rule_utils, baseline_util, oracle_utils):
    """Returns (clamped_headroom_mean, delta_u_rule, clamp_bound_flag)."""
    rule_u = float(np.mean(rule_utils))
    base_u = float(np.mean(baseline_util)) if np.ndim(baseline_util) == 0 else float(np.mean(baseline_util))
    orac_u = float(np.mean(oracle_utils))
    denom = orac_u - base_u
    d_u = rule_u - base_u
    if abs(denom) < 1e-6:
        return float("nan"), d_u, False
    raw = d_u / denom
    clamped = float(np.clip(raw, 0.0, 1.0))
    return clamped, d_u, bool(abs(raw - clamped) > 1e-9)


def pareto_point(rule_name: str, mean_utility: float, mean_latency_ms: float) -> dict:
    return {"rule": rule_name, "utility": float(mean_utility), "latency_ms": float(mean_latency_ms)}
