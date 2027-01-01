"""Block 3: confidence equation + discrete anomaly flags.

C_{i,t} = sigmoid(alpha0 + alpha1*cert_cal + alpha2*S_cross
                  + alpha3*S_neighbor + alpha4*exp(-lam*AoI)
                  - alpha5*A_phys)

A_phys: physics-consistency violation in [0,1] from the arbiter's forward
model: expected EM residual under the claimed hypothesis vs observed RF
feature, plus telemetry impossibility and replay/temporal inconsistency.
Flags: physics_violation, cross_modal_mismatch, replay_stale,
neighbor_outlier, telemetry_impossible, sybil_cluster_anomaly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from awhs_unified.confidence.similarity import (cross_modal_agreement,
                                                temporal_consistency)


@dataclass
class Confidence:
    c: float
    cert: float
    s_cross: float
    s_neighbor: float
    aoi: float
    a_phys: float
    flags: dict = field(default_factory=dict)


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -60, 60))))


def a_phys_score(f_rf, claim, world, node_idx, em_scale: float = 12.0) -> float:
    """Violation of the EM prior under the claimed hypothesis, in [0, 1]."""
    if world is None or f_rf is None or node_idx is None:
        return 0.0
    sig = world.physics_signature(int(node_idx), claim)
    if sig is None:
        return 0.0
    _, exp_shadow, _ = sig
    residual = abs(float(f_rf[10]) - exp_shadow)
    return float(np.clip(residual / em_scale, 0.0, 1.0))


def score_agent(feat_bundle, claim, world, node_idx, h_vec=None,
                pred_next=None, observed_next=None, neighbor_H=None,
                aoi: float = 0.0, alphas=(0.0, 1.0, 0.6, 0.4, 0.5, 0.8),
                lam: float = 0.25, cert_cal: float | None = None,
                prev_pos=None, cur_pos=None, dt: float = 1.0,
                v_max: float = 20.0, line_sizes=None) -> Confidence:
    a0, a1, a2, a3, a4, a5 = alphas
    vp = feat_bundle.vis_probs
    cert = float(np.max(vp)) if vp is not None else 1 / 3.0
    if cert_cal is not None:
        cert = float(cert_cal)
    s_cross = cross_modal_agreement(vp, feat_bundle.f_rf, feat_bundle.f_tel)
    if neighbor_H is not None and len(np.atleast_2d(neighbor_H)) >= 3 \
            and h_vec is not None:
        d = np.linalg.norm(np.asarray(neighbor_H, float) -
                           np.asarray(h_vec, float), axis=1)
        s_neighbor = float(np.exp(-d.mean() / max(d.mean(), 1e-6)))
    else:
        s_neighbor = 0.5
    a_phys = a_phys_score(feat_bundle.f_rf, claim, world, node_idx)
    # anomaly flags
    flags = {}
    flags["physics_violation"] = bool(a_phys > 0.5)
    flags["cross_modal_mismatch"] = bool(s_cross < 0.25)
    tcons = None
    if pred_next is not None and observed_next is not None:
        tcons = temporal_consistency(pred_next, observed_next)
        flags["replay_stale"] = bool(tcons < 0.2)
    if prev_pos is not None and cur_pos is not None and dt > 0:
        jump = float(np.linalg.norm(np.asarray(cur_pos) - np.asarray(prev_pos)))
        flags["telemetry_impossible"] = bool(jump > v_max * dt * 1.5)
    if neighbor_H is not None and line_sizes:
        flags["sybil_cluster_anomaly"] = bool(line_sizes > 1.5 * np.median(line_sizes))
    c = sigmoid(a0 + a1 * cert + a2 * s_cross + a3 * s_neighbor
                + a4 * float(np.exp(-lam * aoi)) - a5 * a_phys)
    return Confidence(c=c, cert=cert, s_cross=s_cross, s_neighbor=s_neighbor,
                      aoi=float(aoi), a_phys=a_phys, flags=flags)
