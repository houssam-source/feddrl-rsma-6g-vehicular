"""Block 1b: RF signal-processing branch (numpy, physical features only).

Features (12-dim): mean/std RSRP, mean/std SNR, spectral centroid + 3 band
energies of the RSRP vector (FFT), temporal fading variance (needs >=2 traces),
path-loss-exponent estimate from a distance reference, EM residual vs the
twin physics model (the arbiter's forward model), Rician-ish K proxy.
"""
from __future__ import annotations

import numpy as np


def rf_features(rf, dist_m: float, expected_pl_db: float) -> np.ndarray:
    """rf: inputs.base.RFTrace | None. expected_pl_db: model path loss at
    dist_m (no shadowing) from the arbiter's EM prior."""
    if rf is None:
        return np.zeros(12, dtype=np.float32)
    rs = np.asarray(rf.rsrp_dbm, dtype=float)
    sn = np.asarray(rf.snr_db, dtype=float)
    k = len(rs)
    feats = np.zeros(12, dtype=np.float32)
    feats[0], feats[1] = rs.mean(), rs.std()
    feats[2], feats[3] = sn.mean(), sn.std()
    if k >= 4:                              # spectral shape of the profile
        spec = np.abs(np.fft.rfft(rs - rs.mean()))
        freqs = np.fft.rfftfreq(k, d=1.0)
        tot = spec.sum() + 1e-12
        feats[4] = float((spec * freqs).sum() / tot)          # centroid
        nb = max(1, len(spec) // 3)
        e = (spec ** 2)
        for b in range(3):
            feats[5 + b] = float(e[b * nb:(b + 1) * nb].sum() / (e.sum() + 1e-12))
    feats[8] = float(np.diff(rs).std()) if len(rs) > 1 else 0.0   # fading var
    # observed PL exponent from single snapshot: n_hat = (PL_obs - PL0)/10log10 d
    pl_obs = 10.0 - rs.mean() if len(rs) else 100.0
    feats[9] = float((pl_obs - 61.0) / max(np.log10(max(dist_m, 1.0)), 1e-6) / 10.0)
    feats[10] = float(pl_obs - expected_pl_db)               # EM residual (dB)
    # K-factor proxy: peak-to-average of |h| if carried, else from rsrp spread
    if rf.h_est is not None:
        m = np.abs(rf.h_est)
        feats[11] = float(m.max() / (m.mean() + 1e-9))
    else:
        feats[11] = float(rs.max() - rs.mean())
    return feats


def pl_model_db(dist_m: float, n: float = 2.4, pl0: float = 61.0) -> float:
    return pl0 + 10 * n * np.log10(max(dist_m, 1.0))
