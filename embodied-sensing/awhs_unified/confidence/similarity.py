"""Block 3a: similarity functions (numpy).

1. cross-modal agreement: visual class-prob vector vs RF-implied state class
   (from EM residual sign/magnitude) vs telemetry-implied (link_q, shadow).
2. vantage-neighbor similarity: cosine + Mahalanobis over temporal features H
   on the same axis line (shared vantage => correlated failure mode).
3. temporal consistency: cosine(pred_next_H_t, observed_H_{t+1}) — low values
   are the primary stale-replay tell (forged clock, frozen content).
"""
from __future__ import annotations

import numpy as np


def rf_implied_probs(f_rf: np.ndarray, thresh_blocked_db=8.0,
                     thresh_scatter_db=3.0) -> np.ndarray:
    """Map EM residual (feature idx 10) + SNR spread to a crude state class
    distribution over (los, blocked, scatterer_moved)."""
    res = float(f_rf[10]) if len(f_rf) > 10 else 0.0
    fade = float(f_rf[8]) if len(f_rf) > 8 else 0.0
    if res >= thresh_blocked_db:
        p = np.array([0.05, 0.85, 0.10])
    elif res >= thresh_scatter_db or fade > 4.0:
        p = np.array([0.15, 0.15, 0.70])
    else:
        p = np.array([0.80, 0.08, 0.12])
    return p / p.sum()


def cos_sim(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb + 1e-12))


def cross_modal_agreement(vis_probs, f_rf, f_tel) -> float:
    """0..1 agreement between the three modality-implied state distributions."""
    p_v = np.asarray(vis_probs if vis_probs is not None else np.full(3, 1 / 3))
    p_r = rf_implied_probs(f_rf)
    # telemetry-implied: link_q high -> los; low -> blocked
    lq = float(f_tel[7]) if len(f_tel) > 7 else 0.5
    p_t = np.array([lq, 1 - lq, 0.15])
    p_t = p_t / p_t.sum()
    s = 0.5 * (np.minimum(p_v, p_r).sum() + np.minimum(p_v, p_t).sum())
    return float(np.clip(s, 0.0, 1.0))


def mahalanobis_batch(H: np.ndarray) -> np.ndarray:
    """Per-row Mahalanobis distance to the batch mean (neighbor outlier score).
    Regularized covariance; rows are agent H_t vectors sharing a line."""
    H = np.atleast_2d(H)
    if len(H) < 3:
        return np.zeros(len(H))
    mu = H.mean(0)
    X = H - mu
    cov = np.cov(X.T) + 1e-4 * np.eye(H.shape[1])
    try:
        inv = np.linalg.pinv(cov)
    except np.linalg.LinAlgError:
        return np.zeros(len(H))
    return np.einsum("ij,jk,ik->i", X, inv, X)


def temporal_consistency(pred_next: np.ndarray, observed_next: np.ndarray) \
        -> float:
    return cos_sim(pred_next, observed_next)
