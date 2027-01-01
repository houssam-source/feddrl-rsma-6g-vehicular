"""Receiver-steered mmWave directional beam alignment (fixes Phase-1 V6).

Phase-1 V6 (axis_wave/v6.json): steering the narrow lobe along the TRAFFIC-LANE
axis rather than toward the fusion point collapses delivery whenever the FP is
off-axis; omnidirectional pays no pointing loss but full TX power per message.
Here the lobe is steered toward the RECEIVER/FUSION POINT: pointing error is
only alignment jitter; charging = per-re-cluster steering energy.

Model: p_ok = clip(1 - (err/theta_3dB)^2, 0, 1) * exp(-d / L_AUT) * G_a_gain
energy per message = e_tx_vote / G_a + e_rx (array gain discount)
+ steering_energy on re-cluster frames.
"""
from __future__ import annotations

import numpy as np

FIELD_W = 100.0
L_AUT = 50.0
E_TX_VOTE, E_RX = 4.5e-5, 2.0e-5
STEER_J_PER_NODE = 2.0e-4


def _p_from_err(err_deg: float, theta: float, d: float) -> float:
    th = max(theta, 1e-6)
    return float(np.clip(1.0 - (err_deg / th) ** 2, 0.0, 1.0)) * \
        float(np.exp(-d / L_AUT))


def delivery_stats(mode: str, rng: np.random.Generator, n_nodes: int,
                   line_dir, line_cent, fp_pos, theta: float = 8.0,
                   gain_dbi: float = 24.0, jitter_deg: float = 2.0,
                   frames: int = 40, recluster_every: int = 8,
                   d_m: float = 60.0):
    """Per-frame delivery + energy for one line under a steering mode."""
    vec = np.asarray(fp_pos) - np.asarray(line_cent)
    d = float(np.linalg.norm(vec)) if np.linalg.norm(vec) > 1e-9 else d_m
    g_lin = 10 ** (gain_dbi / 10.0)
    p_ok, energy = [], []
    for fr in range(frames):
        if mode == "omni":
            p = 0.995 * np.exp(-d / (3 * L_AUT))
            e_msg = E_TX_VOTE + E_RX
        elif mode == "axis_broken":
            ang = np.degrees(np.arccos(np.clip(
                abs(float(np.asarray(line_dir) @ (vec / max(d, 1e-9)))),
                -1.0, 1.0)))
            err = max(0.0, ang + float(rng.normal(0, jitter_deg)))
            p = _p_from_err(err, theta, d)
            e_msg = E_TX_VOTE / g_lin + E_RX
        elif mode == "rx_steer":
            err = max(0.0, float(abs(rng.normal(0, jitter_deg))))
            p = _p_from_err(err, theta, d)
            e_msg = E_TX_VOTE / g_lin + E_RX
        else:
            raise ValueError(mode)
        steer = n_nodes * STEER_J_PER_NODE if (mode != "omni" and
                                               fr % recluster_every == 0) else 0.0
        p_ok.append(float(rng.random() < p))
        energy.append(steer + n_nodes * e_msg)
    arr = np.asarray(p_ok, float)
    return {"delivery_pct": 100.0 * float(arr.mean()),
            "energy_j_total": float(np.sum(energy)),
            "energy_j_per_msg": float(np.sum(energy)) / max(n_nodes * frames, 1)}
