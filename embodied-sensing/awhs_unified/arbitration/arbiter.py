"""Block 4: AoI & trust arbitration -> ValidatedBelief B_t.

Pipeline per decision round:
  1. freshness: weights carry exp(-aoi/staleness) decay (core semantics);
     fully stale observations (aoi > stale_max) are dropped before voting.
  2. physics veto: a_phys violation >= veto threshold zeroes the vote weight —
     a MEASURABLE quantity from the EM forward model, replacing the core's
     dice-roll p_detect/p_accuse oracle (weak-prior regimes rescale the
     threshold instead, emulating lower p_detect, per E8/S2).
  3. reputation: sim.trust.TrustLedger EMA updates (reused read-only).
  4. intra-line tally_ds (5-slot dead-sink), Level-1 per-line kappa cap,
     Level-2 line-quorum cap on union(weight-saturated, veto-dominated).
  5. inter-line fold_ds (associative -> grouping provably belief-preserving).
  6. dual quorum decide_ds (tau, phi) + sink escalation + abstain flag.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from awhs_unified.arbitration.fusion_ds import (SINK, decide_ds, fold_ds,
                                                tally_ds)
from awhs_unified.arbitration.line_cap import (line_quorum_cap, per_line_cap)
from sim.trust import TrustLedger  # reuse (read-only import, no modification)

HYP3 = ("los", "blocked", "scatterer_moved")


@dataclass
class ValidatedBelief:
    mass: np.ndarray
    top: str
    accepted: bool
    pcw: float
    sink_mass: float
    escalated: bool
    abstain_recommended: bool
    vetoed_nodes: np.ndarray
    line_veto_rates: dict
    level2_triggered: bool
    lines: dict = field(default_factory=dict)   # lid -> {mass, surv_w, total_w}

    @property
    def n_lines(self) -> int:
        return len(self.lines)


def arbitrate(claims, weights, aoi, a_phys, labels, cfg_fusion: dict,
              ledger: TrustLedger, veto_threshold: float = 0.5,
              stale_max: float = 100.0, line_quorum: bool = True
              ) -> ValidatedBelief:
    claims = np.asarray(claims, dtype=object)
    weights = np.asarray(weights, dtype=float)
    aoi = np.asarray(aoi, dtype=float)
    a_phys = np.asarray(a_phys, dtype=float)
    labels = np.asarray(labels, dtype=int)
    kappa = float(cfg_fusion["fingerprint_class_cap"])
    tau = float(cfg_fusion["quorum_tau"])
    phi = float(cfg_fusion["physics_quorum_phi"])
    sink_esc = float(cfg_fusion.get("sink_escalate", 0.15))

    stale = aoi > stale_max
    vetoed = (a_phys >= veto_threshold) | stale
    idx = np.flatnonzero(~stale)
    if len(idx):
        ledger.update(idx, vetoed[idx])

    w = np.where(vetoed, 0.0, weights)
    lids = sorted(int(x) for x in np.unique(labels))
    stats, veto_rates = {}, {}
    for lid in lids:
        m = labels == lid
        surv, tot = float(w[m].sum()), float(weights[m].sum())
        veto_rates[lid] = 1.0 - surv / max(tot, 1e-12)
        stats[lid] = {"claims": claims[m], "w": w[m], "total_w": tot,
                      "surv_w": surv}

    # Level-1: per-line cap on SURVIVING totals (TrustLedger semantics)
    surv_vec = np.array([stats[k]["surv_w"] for k in lids])
    capped1, _ = per_line_cap(surv_vec, kappa)
    for k, before, after in zip(lids, surv_vec, capped1):
        if before > 1e-12 and abs(after - before) > 1e-15:
            s = stats[k]
            s["w"] = s["w"] * (after / before)
            s["surv_w"] = after

    # Level-2: line-quorum cap (A6 ablation: line_quorum=False -> Level-1 only)
    vr = np.array([veto_rates[k] for k in lids]) if line_quorum else None
    res2 = line_quorum_cap(capped1, kappa, phi, line_veto_rates=vr)
    for pos, k in enumerate(lids):
        if abs(res2.weights[pos] - capped1[pos]) > 1e-15:
            s = stats[k]
            s["w"] = s["w"] * (res2.weights[pos] / max(capped1[pos], 1e-12))
            s["surv_w"] = float(res2.weights[pos])

    for s in stats.values():
        s["mass"] = tally_ds(s["claims"], s["w"])
    fused = fold_ds([stats[k]["mass"] for k in lids])
    tot_w = float(weights[~stale].sum())
    surv_w = float(np.sum([stats[k]["surv_w"] for k in lids]))
    pcw = surv_w / max(tot_w, 1e-12)
    top, accepted, escalated = decide_ds(fused, tau, phi, pcw, sink_esc)
    return ValidatedBelief(
        mass=fused, top=HYP3[int(np.argmax(fused[:3]))], accepted=accepted,
        pcw=pcw, sink_mass=float(fused[SINK]), escalated=escalated,
        abstain_recommended=bool(res2.abstain_recommended),
        vetoed_nodes=np.flatnonzero(vetoed), line_veto_rates=veto_rates,
        level2_triggered=bool(res2.triggered),
        lines={k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else float(vv))
                   for kk, vv in stats[k].items()} for k in lids},
    )
