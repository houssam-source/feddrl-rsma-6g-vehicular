"""Block 1c: telemetry encoder (numpy).

Features (8-dim): normalized pos(3)/vel(3), battery, link_q; plus a motion
plausibility score = max implied speed vs physical ceiling, used by the replay
detector (a stale replay whose telemetry clock was forged advances while the
replayed RF/visual do not -> mismatch).
"""
from __future__ import annotations

import numpy as np

V_MAX = 20.0  # m/s physical UAV ceiling for this scenario [ASSUMPTION]


def telemetry_features(tel, arena: float = 500.0) -> np.ndarray:
    if tel is None:
        return np.zeros(9, dtype=np.float32)
    pos = np.asarray(tel.pos, dtype=float)
    vel = np.asarray(tel.vel, dtype=float)
    f = np.zeros(9, dtype=np.float32)
    f[:3] = pos / arena
    f[3:6] = vel / V_MAX
    f[6] = tel.battery
    f[7] = tel.link_q
    speed = float(np.linalg.norm(vel[:2]))
    f[8] = np.clip(speed / V_MAX, 0.0, 2.0)
    return f


def motion_plausibility(prev_pos, cur_pos, dt: float) -> float:
    """0 = plausible, ->1 = impossible jump (GPS drift / Sybil tell)."""
    if prev_pos is None or cur_pos is None or dt <= 0:
        return 0.0
    d = float(np.linalg.norm(np.asarray(cur_pos) - np.asarray(prev_pos)))
    return float(np.clip(d / (V_MAX * dt) - 1.0, 0.0, 1.0))
