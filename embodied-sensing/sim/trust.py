"""Trust layer: reputation update against physics-arbiter verdicts, freshness decay,
Sybil-weight control via channel-bound identity."""
from __future__ import annotations

import numpy as np


class TrustLedger:
    def __init__(self, n: int, cfg: dict):
        self.r = np.full(n, float(cfg["reputation_init"]))
        self.lr = float(cfg["reputation_lr"])
        self.floor = float(cfg["reputation_floor"])
        self.penalty = float(cfg["physics_penalty"])
        # channel-based identity: pairwise RF fingerprint multiplicity cap.
        # Agents sharing one physical vantage/failure mode share a fingerprint class;
        # weight of a class is capped so 100 colluding clones != 100 independent votes.
        self.class_cap = float(cfg.get("fingerprint_class_cap", 0.25))

    def update(self, idx: np.ndarray, vetoed: np.ndarray):
        """EMA reputation toward the physics verdict; vetoed agents decay multiplicatively."""
        for i, v in zip(idx, vetoed):
            if v:
                self.r[i] = max(self.floor, self.r[i] * (1.0 - self.penalty))
            else:
                self.r[i] += self.lr * (1.0 - self.r[i])

    def weight(self, quality: np.ndarray, age_slots: np.ndarray,
               staleness: float) -> np.ndarray:
        freshness = np.exp(-age_slots / max(staleness, 1e-9))
        return quality * self.r * freshness

    def cap_correlated(self, w: np.ndarray, fingerprint_class: np.ndarray) -> np.ndarray:
        """Cap total weight per fingerprint class at class_cap * (total honest weight)."""
        out = w.copy()
        for c in np.unique(fingerprint_class):
            mask = fingerprint_class == c
            cap = self.class_cap * w.sum()
            if w[mask].sum() > cap:
                out[mask] *= cap / w[mask].sum()
        return out
