"""Hierarchical axis fusion (AWHS brief Sec. 2.3-2.4).

Intra-line: votes -> physics_veto -> per-line DS mass (closed form for simple
support masses; V1 asserts bit-level equality with sim.fusion.tally).
Capping:
  cap='line'  : TrustLedger.cap_correlated on per-line SUMMED weights, applied
                before inter-line folding (fingerprint = line id; singletons get
                their own class). Refold per line with scaled weights so the
                simple-support semantics stay exact.
  cap='fleet' : node-level cap with random fingerprint classes (today's sim).
  cap='none'  : no cap.
Inter-line: fold line masses with combine_conjunctive from vacuous [0,0,0,1].
Global pcw = sum_L survivors_L / sum_L total_L; decision = sim.fusion.decide.
"""
from __future__ import annotations

import numpy as np

from sim.fusion import HYPOTHESES, combine_conjunctive, decide, tally

H = len(HYPOTHESES)
VACUOUS = np.array([0.0, 0.0, 0.0, 1.0])


def simple_support_fold(claims: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """EXACT conjunctive fold of discount(onehot(claim_i), w_i) under the repo's
    conflict->unknown operator (which revives unknown mass on later same-claim
    votes -- closed forms that ignore revival are WRONG; V1 caught this).
    Per-vote update (claim c, weight w), matching sim.fusion.tally exactly:
        M[c] += w * M[Theta]
        M[Theta] = (1-w) * M[Theta] + w * (1 - M[c]_old - M[Theta]_old)
        M[k] *= (1-w)  for k not in {c, Theta}
    Fold order = descending weight (same as tally) for determinism."""
    w = np.asarray(weights, dtype=float)
    c = np.asarray(claims)
    if c.dtype.kind in "iuf":
        idx = c.astype(int)
    else:
        idx = np.array([HYPOTHESES.index(x) for x in c], dtype=int)
    m = np.zeros(H)
    m[H - 1] = 1.0
    for i in np.argsort(-w, kind="stable"):
        wi = w[i]
        ci = int(idx[i])
        if ci == H - 1 or wi <= 0.0:          # vacuous / zero weight: identity
            continue
        if wi >= 1.0:                          # pure vote: c = old c + old Theta
            keep = m[ci] + m[H - 1]
            m[:] = 0.0
            m[ci] = keep
            m[H - 1] = 1.0 - keep
            continue
        other = 1.0 - m[ci] - m[H - 1]
        for k in range(H):
            if k != ci and k != H - 1:
                m[k] *= (1.0 - wi)
        m[ci] = m[ci] + wi * m[H - 1]
        m[H - 1] = (1.0 - wi) * m[H - 1] + wi * other
    return m / max(m.sum(), 1e-12)


def _line(claims, w_surv, w_total):
    return {"mass": simple_support_fold(claims, w_surv),
            "surv_w": float(np.sum(w_surv)), "total_w": float(np.sum(w_total)),
            "claims": claims, "w": w_surv}


def axis_fusion(claims, weights, vetoed, labels, cap_mode, ledger, node_fp=None):
    """Returns (mass, per-line stats dict)."""
    claims = np.asarray(claims, dtype=object)
    weights = np.asarray(weights, dtype=float)
    if cap_mode == "fleet" and ledger is not None and node_fp is not None:
        weights = ledger.cap_correlated(weights, node_fp)
    w_surv = np.where(vetoed, 0.0, weights)
    stats = {}
    for lid in np.unique(labels):
        if lid >= 0:
            m = labels == lid
            stats[int(lid)] = _line(claims[m], w_surv[m], weights[m])
        else:
            for node in np.flatnonzero(labels == -1):
                stats[-1000 - int(node)] = _line(claims[node: node + 1],
                                                 w_surv[node: node + 1],
                                                 weights[node: node + 1])
    if cap_mode == "line":
        keys = np.array(sorted(stats))
        tw = np.array([stats[k]["total_w"] for k in keys])
        fp = np.array([k if k >= 0 else 10 ** 6 + abs(int(k)) for k in keys])
        capped = ledger.cap_correlated(tw, fp)
        for k, a, b in zip(keys, tw, capped):
            s = stats[k]
            if a > 1e-12 and abs(b - a) > 1e-15:
                f = b / a
                s.update({"mass": simple_support_fold(s["claims"], s["w"] * f),
                          "surv_w": s["surv_w"] * f, "total_w": float(b)})
    return fold_lines(stats), stats


def fold_lines(stats) -> np.ndarray:
    fused = VACUOUS.copy()
    for k in sorted(stats):
        fused = combine_conjunctive(fused, stats[k]["mass"])
    return fused


def axis_decision(claims, weights, vetoed, labels, cap_mode, ledger, cfg,
                  node_fp=None, tau=None, phi=None):
    mass, stats = axis_fusion(claims, weights, vetoed, labels, cap_mode, ledger, node_fp)
    tot = sum(s["total_w"] for s in stats.values())
    surv = sum(s["surv_w"] for s in stats.values())
    pcw = surv / max(tot, 1e-12)
    top, accepted = decide(mass, tau if tau is not None else cfg["fusion"]["quorum_tau"],
                           phi if phi is not None else cfg["fusion"]["physics_quorum_phi"],
                           pcw)
    return mass, top, accepted, pcw


def flat_decision(claims, weights, vetoed, cfg, tau=None, phi=None,
                  cap_mode="fleet", ledger=None, node_fp=None):
    """Flat single-pool path. cap='line' is undefined without lines -> treated
    as 'none' (logged in the report)."""
    w = np.asarray(weights, dtype=float)
    if cap_mode == "fleet" and ledger is not None and node_fp is not None:
        w = ledger.cap_correlated(w, node_fp)
    ws = np.where(vetoed, 0.0, w)
    mass = simple_support_fold(np.asarray(claims, dtype=object), ws)
    tot, surv = float(w.sum()), float(ws.sum())
    pcw = surv / max(tot, 1e-12)
    top, accepted = decide(mass, tau if tau is not None else cfg["fusion"]["quorum_tau"],
                           phi if phi is not None else cfg["fusion"]["physics_quorum_phi"],
                           pcw)
    return mass, top, accepted, pcw


def kl_mass(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(p, 1e-12, None)
    q = np.clip(q, 1e-12, None)
    return float((p * np.log(p / q)).sum())


def flat_reference(claims, weights, vetoed) -> np.ndarray:
    """The existing loop reference: sim.fusion.tally."""
    votes = [{"claim": c, "w": float(x)} for c, x in zip(claims, weights)]
    return tally(votes, vetoed)
