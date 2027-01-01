"""Block 4b: hierarchical two-level influence cap (Level-1 kappa + Level-2 line
quorum cap).

Phase-1 V2 finding (axis_wave/v3.json): the per-line/fingerprint cap (kappa=0.25
of total weight, sim/trust.py TrustLedger.cap_correlated semantics) is
EXPLOITABLE under whole-line capture -- FA 0.262 at beta=0.4 vs 0.000 scatter.

DESIGN NOTE (deviation from the brief's literal wording, logged):
The brief specifies detecting "ceil(beta*L) lines at the kappa ceiling". That
trigger is NOT observable under realistic multi-line capture: a line saturates
the kappa*W ceiling only by carrying >= kappa*W ALONE, so with kappa=0.25 at
most floor(1/kappa)=4 lines can ever saturate and a diluted multi-line seizure
(6+ lines x ~6% of W) never saturates ANY line (regression test proven). The
system also does not know beta.
Level-2 therefore clamps a GROUP defined by the union of two observable signals:
  (a) weight-saturated lines (w_L >= kappa*W)  -- catches single-line capture;
  (b) veto-dominated lines (line veto-rate >= theta_veto) -- physics arbiter
      output: a captured line has veto rate ~ p_detect (0.95) vs honest ~
      p_accuse (0.02). This catches multi-line / Sybil-spread capture.
The group is treated as ONE correlated fingerprint class under Level-1
semantics: its combined influence is capped at kappa*W by proportional
rescaling (unsaturated honest lines untouched), and an abstain recommendation
fires when the remaining honest weight fraction cannot sustain phi.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class QuorumCapResult:
    weights: np.ndarray          # level-2 capped line weights
    saturated: np.ndarray        # bool mask of clamped lines (union of a/b)
    n_saturated: int
    triggered: bool              # group exceeded its kappa*W class budget
    scale: float                 # multiplier applied to the group
    budget: float                # kappa * W (one class share)
    honest_fraction: float       # non-group weight / total capped weight
    abstain_recommended: bool    # honest_fraction < phi after capping


def per_line_cap(line_weights, kappa: float):
    """Level-1: cap each line's total influence at kappa * W (W = pre-cap total),
    mirroring TrustLedger.cap_correlated with one fingerprint class per line.
    Returns (capped_weights, per_line_factors)."""
    w = np.asarray(line_weights, dtype=float)
    cap = float(kappa) * float(w.sum())
    out = w.copy()
    factors = np.ones_like(w)
    if cap > 0.0:
        over = w > cap
        factors[over] = cap / w[over]
        out[over] *= factors[over]
    return out, factors


def line_quorum_cap(line_weights, kappa: float, phi: float,
                    line_veto_rates=None, theta_veto: float = 0.5,
                    tol: float = 1e-12):
    """Level-2 line-quorum cap. line_weights: Level-1 capped line totals
    (singletons included as pseudo-lines). line_veto_rates: per-line fraction
    of physics-vetoed weight this round (None -> weight-saturation only)."""
    w = np.asarray(line_weights, dtype=float)
    total = float(w.sum())
    cap = float(kappa) * total
    if cap <= 0.0:
        return QuorumCapResult(w.copy(), np.zeros(len(w), dtype=bool), 0,
                               False, 1.0, cap, 1.0, False)
    group = w >= cap - max(tol, 1e-9 * cap)          # (a) weight-saturated
    if line_veto_rates is not None:                  # (b) veto-dominated
        vr = np.asarray(line_veto_rates, dtype=float)
        group |= vr >= float(theta_veto)
    n_group = int(group.sum())
    out = w.copy()
    scale = 1.0
    budget = cap  # one correlated class may not exceed kappa*W COMBINED
    group_total = float(w[group].sum()) if n_group else 0.0
    triggered = group_total > budget + tol
    if triggered:
        scale = budget / group_total
        out[group] *= scale
    honest = float(out[~group].sum())
    honest_fraction = honest / max(float(out.sum()), 1e-12)
    return QuorumCapResult(
        weights=out, saturated=group, n_saturated=n_group,
        triggered=triggered, scale=scale, budget=budget,
        honest_fraction=honest_fraction,
        abstain_recommended=honest_fraction < float(phi),
    )
