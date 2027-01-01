"""Wave clock + mobility + beam model (AWHS brief Sec. 2.2, 2.5).

ONE clock schedules both the sensing wavefront (which lines probe) and the
transmission order (which lines push summaries as the front crosses them).

ASSUMPTIONS (no such params exist in the repo config — logged in Deviations):
  field_width=100 m, lane_width=2 m, drone speed 10 m/frame,
  v_wave=12.5 m/frame (front crosses the field in 8 frames),
  frame_time_ms=100, L_aut=50 m, theta_3dB=8 deg, G_a=24 dBi,
  steering cost 2e-4 J/node per re-cluster frame, W_probe=cfg d_hyp=8.
"""
from __future__ import annotations

import numpy as np

FIELD_W = 100.0
LANE_W = 2.0
SPEED = 10.0
V_WAVE = 12.5
FRAME_MS = 100.0
L_AUT = 50.0
THETA_3DB = 8.0
G_A_LIN = 10 ** (24.0 / 10.0)
STEER_J = 2.0e-4


def step_positions(pos: np.ndarray, rng: np.random.Generator,
                   speed: float = SPEED, field: float = FIELD_W) -> np.ndarray:
    """Random-walk mobility on a torus field (repo has no mobility model)."""
    return (pos + rng.normal(0.0, speed, pos.shape)) % field


def age_quality(age: float, cfg: dict) -> float:
    """Age-dependent cache quality: freshness decay from TrustLedger.weight."""
    return float(np.exp(-age / max(cfg["sensing"]["obs_staleness_slots"], 1e-9)))


class WaveClock:
    def __init__(self, field: float = FIELD_W, v: float = V_WAVE):
        self.field, self.v = field, v
        self.x = 0.0

    def advance(self) -> float:
        prev = self.x
        self.x = (self.x + self.v) % self.field
        return prev

    def ahead(self, cx: np.ndarray) -> np.ndarray:
        """1-D ahead distance of line centroids from the front (>=0)."""
        return (np.asarray(cx) - self.x) % self.field

    def probe_set(self, cx: np.ndarray, w_budget: int) -> np.ndarray:
        """Top-W lines ahead of the front probe this frame."""
        order = np.argsort(self.ahead(cx))
        return order[:w_budget]

    def crossed(self, prev_x: float, cx: np.ndarray) -> np.ndarray:
        """Lines the front crossed since prev_x -> transmission window."""
        a_prev = (cx - prev_x) % self.field
        a_now = (cx - self.x) % self.field
        return np.flatnonzero(a_now < a_prev)


def beam_p_ok(line_dir: np.ndarray, line_cent: np.ndarray, fp_pos: np.ndarray,
              rng: np.random.Generator, theta_deg: float = THETA_3DB,
              l_aut: float = L_AUT, align_jitter_deg: float = 2.0) -> tuple[float, float]:
    """Directional mmWave link quality for a line->FP push (brief 2.5).
    Returns (p_ok, d_link)."""
    vec = fp_pos - line_cent
    d = float(np.linalg.norm(vec))
    if d < 1e-9:
        return 1.0, 0.0
    u = vec / d
    cosang = float(np.clip(np.abs(line_dir @ u), -1.0, 1.0))
    ang = np.degrees(np.arccos(cosang))
    err = max(0.0, ang + float(rng.normal(0.0, align_jitter_deg)))
    th = max(theta_deg, 1e-6)
    p = float(np.clip(1.0 - (err / th) ** 2, 0.0, 1.0)) * float(np.exp(-d / l_aut))
    return p, d


def beam_energy(cfg: dict, n_msgs: float, directional: bool) -> float:
    e = cfg["energy"]
    per = (e["e_tx_vote_j"] / G_A_LIN + e["e_rx_j"]) if directional \
        else (e["e_tx_vote_j"] + e["e_rx_j"])
    return n_msgs * per
