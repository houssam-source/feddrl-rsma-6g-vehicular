"""Block 4a: strictly associative 5-slot dead-sink Dempster conjunctive fusion.

Phase-1 V1 structural finding (axis_wave/v1.json): sim.fusion.combine_conjunctive
routes conflict mass to Theta (the full frame). Theta is NOT absorbing -- it
re-intersects into concrete hypotheses on later votes ("revival"), so the
operator is commutative but NOT associative, and hierarchical line folding
changes the fused belief exactly in the Byzantine (contradictory-claims) regime.

Fix (additive; sim/fusion.py untouched): the true Dempster conjunctive rule on
the semilattice {conflict < singleton_h < Theta}:
    h_i &cap; h_j = h_i iff i == j else conflict (the empty set, absorbing);
    Theta &cap; x = x;   conflict &cap; x = conflict  (NEVER revives).
A meet-semilattice product extended bilinearly is commutative and associative,
so per-line grouping is now provably belief-preserving: hierarchical == flat.

Slots: 0 los | 1 blocked | 2 scatterer_moved | 3 unknown (Theta, open world)
       4 conflict (absorbing dead sink -> escalation / abstain signal)
"""
from __future__ import annotations

import numpy as np

HYPOTHESES_DS = ("los", "blocked", "scatterer_moved", "unknown", "conflict")
THETA = 3
SINK = 4
N5 = 5
VACUOUS_DS = np.array([0.0, 0.0, 0.0, 1.0, 0.0])

# Precomputed meet table on the 5-element mass basis.
_MEET = np.zeros((N5, N5), dtype=int)
for _i in range(N5):
    for _j in range(N5):
        if _i == SINK or _j == SINK:
            _MEET[_i, _j] = SINK
        elif _i == THETA:
            _MEET[_i, _j] = _j
        elif _j == THETA:
            _MEET[_i, _j] = _i
        elif _i == _j:
            _MEET[_i, _j] = _i
        else:
            _MEET[_i, _j] = SINK


def combine_conjunctive_ds(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Commutative, associative conjunctive rule with absorbing conflict sink.

    Total mass is preserved by construction (products of normalized inputs sum
    to 1); the division guards accumulated float drift only, mirroring sim/fusion.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != (N5,) or b.shape != (N5,):
        raise ValueError(f"expected 5-slot mass vectors, got {a.shape} and {b.shape}")
    outer = a[:, None] * b[None, :]
    m = np.bincount(_MEET.ravel(), weights=outer.ravel(), minlength=N5).astype(float)
    return m / max(m.sum(), 1e-12)


def discount_ds(mass: np.ndarray, w: float) -> np.ndarray:
    """Smets discounting: concrete commitments (incl. any sunk conflict, treated
    as a commitment) scale by w; unknown (Theta) absorbs the difference.

    In-pipeline inputs are one-hot votes (no sink mass), so this coincides with
    sim.fusion.discount on every vote the core path ever produces.
    """
    m = np.asarray(mass, dtype=float).copy()
    m[:3] *= w
    m[SINK] *= w
    m[THETA] = max(1.0 - m[:3].sum() - m[SINK], 0.0)
    return m


def simple_support_fold_ds(claims, weights) -> np.ndarray:
    """Closed-form fold of discounted one-hot votes (vectorized, order-free).

    With q_i = 1 - w_i (a vote's Theta share), S_c = votes claiming c:
        m[c]      = (1 - prod_{i in S_c} q_i) * prod_{j not in S_c} q_j
                    (at least one same-claim vote takes its singleton share;
                     every OTHER-claim vote must take its Theta share)
        m[Theta]  = prod_j q_j
        m[sink]   = 1 - m[concrete] - m[Theta]   (clamped >= 0 for float drift)
    'unknown' votes discount to pure Theta and are exact identities -> excluded.
    Equivalent to reduce(combine_conjunctive_ds, discount_ds(one-hot)) --
    asserted < 1e-12 in tests/unified/test_invariants.py.
    """
    idx = np.asarray(claims)
    if idx.dtype.kind not in "iuf":
        idx = np.array([HYPOTHESES_DS.index(x) for x in idx], dtype=int)
    else:
        idx = idx.astype(int)
    w = np.clip(np.asarray(weights, dtype=float), 0.0, 1.0)
    m = np.zeros(N5)
    if len(w) == 0:
        return VACUOUS_DS.copy()
    keep = (idx != THETA) & (idx != SINK)
    idx, w = idx[keep], w[keep]
    if len(w) == 0:
        return VACUOUS_DS.copy()
    q = 1.0 - w
    P_all = float(np.prod(q))
    m[THETA] = P_all
    for c in range(3):
        sel = idx == c
        if sel.any():
            m[c] = (1.0 - float(np.prod(q[sel]))) * float(np.prod(q[~sel]))
    m[SINK] = max(1.0 - m[:4].sum(), 0.0)
    return m / max(m.sum(), 1e-12)


def tally_ds(claims, weights, vetoed=None) -> np.ndarray:
    """Aggregate votes into one 5-slot mass; vetoed votes enter with weight 0.
    Determinism: votes processed in descending-weight order (result is
    order-independent in exact arithmetic; this pins the float rounding path)."""
    w = np.asarray(weights, dtype=float).copy()
    if vetoed is not None:
        w = np.where(np.asarray(vetoed, dtype=bool), 0.0, w)
    return simple_support_fold_ds(np.asarray(claims), w)


def fold_ds(masses) -> np.ndarray:
    """Left-fold of arbitrary 5-slot masses (identity = VACUOUS_DS)."""
    fused = VACUOUS_DS.copy()
    for m in masses:
        fused = combine_conjunctive_ds(fused, m)
    return fused


def decide_ds(fused: np.ndarray, tau: float, phi: float, pcw: float,
              sink_escalate: float | None = None) -> tuple[str, bool, bool]:
    """Accept iff top concrete mass >= tau AND pcw >= phi (quorum-gated, core
    semantics preserved). Escalation fires when absorbing-conflict mass crosses
    sink_escalate; abstain/probe is recommended whenever escalation fires or a
    rejection carries nonzero sunk conflict."""
    fused = np.asarray(fused, dtype=float)
    top = int(np.argmax(fused[:3]))
    accepted = bool(fused[top] >= tau and pcw >= phi)
    escalated = bool(sink_escalate is not None and fused[SINK] >= sink_escalate)
    return HYPOTHESES_DS[top], accepted, escalated
