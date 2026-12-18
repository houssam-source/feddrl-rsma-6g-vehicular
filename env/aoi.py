import numpy as np


class AoITracker:
    def __init__(self, K: int, K_U: int, cfg: dict):
        self.K = K
        self.K_U = K_U
        self.delta_clip = cfg["aoi"]["delta_clip"]
        self.init_max = cfg["aoi"]["initial_aoi_max"]
        self.delta = np.ones(K, dtype=np.float64)

    def reset(self, rng: np.random.Generator):
        self.delta = np.ones(self.K, dtype=np.float64)
        if self.K_U > 0:
            self.delta[: self.K_U] = rng.integers(1, self.init_max + 1, size=self.K_U)

    def update(self, success: np.ndarray):
        self.delta = np.where(success > 0, 1.0, self.delta + 1.0)
        return self.delta

    def normalized(self) -> np.ndarray:
        return np.minimum(self.delta / self.delta_clip, 1.0)

    def mean_urllc(self) -> float:
        if self.K_U == 0:
            return 0.0
        return float(np.mean(self.delta[: self.K_U]))
