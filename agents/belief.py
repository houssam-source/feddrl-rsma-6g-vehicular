"""Shared belief system for the FedDRL-RSMA framework.

The BS maintains a single belief state that is broadcast to (shared by) all vehicles:
a per-vehicle success-probability EMA over uRLLC deliveries plus low-dimensional
statistics of the uRLLC AoI field and mobility class. Controllers (FedDQN, A* scheduler)
can append the belief vector to their state and/or use it to score decisions under
delayed or noisy feedback.
"""

import numpy as np


class SharedBelief:
    def __init__(self, K: int, K_U: int, decay: float = 0.9):
        self.K = K
        self.K_U = K_U
        self.decay = float(decay)
        self.p_succ = np.full(max(K_U, 1), 0.8, dtype=np.float64)
        self.last_u = np.zeros(max(K_U, 1), dtype=np.float64)

    def reset(self):
        self.p_succ[:] = 0.8
        self.last_u[:] = 0.0

    def update(self, u_k: np.ndarray):
        u = np.asarray(u_k, dtype=np.float64)[: self.K_U]
        self.last_u = u.copy()
        self.p_succ = self.decay * self.p_succ + (1.0 - self.decay) * u

    def expected_aoi(self, aoi_now: np.ndarray) -> np.ndarray:
        """E[AoI(t+1)] = p_succ * 1 + (1 - p_succ) * (AoI(t) + 1) per uRLLC vehicle."""
        if self.K_U == 0:
            return np.zeros(0)
        aoi = np.asarray(aoi_now, dtype=np.float64)[: self.K_U]
        return self.p_succ * 1.0 + (1.0 - self.p_succ) * (aoi + 1.0)

    def vector(self, env) -> np.ndarray:
        """Compact broadcast belief (shared by all vehicles)."""
        if self.K_U == 0:
            return np.zeros(4, dtype=np.float64)
        aoi_norm = np.minimum(env.aoi.delta[: self.K_U] / env.aoi.delta_clip, 1.0)
        doppler = env.channel.speed_kmh / max(env.cfg["system"]["max_speed_kmh"], 1e-9)
        return np.array([
            float(np.mean(self.p_succ)),
            float(np.std(self.p_succ)),
            float(np.mean(aoi_norm)),
            float(np.mean(doppler[: self.K_U])),
        ], dtype=np.float64)
