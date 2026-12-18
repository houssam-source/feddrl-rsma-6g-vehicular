import numpy as np


class ParameterSketcher:
    def __init__(self, param_dim: int, sketch_dim: int, seed: int):
        rng = np.random.default_rng(seed)
        self.S = (rng.standard_normal((sketch_dim, param_dim)) / np.sqrt(param_dim)).astype(np.float32)

    def project(self, flat: np.ndarray) -> np.ndarray:
        return self.S @ flat

    def drift(self, sketches: list[np.ndarray], global_flat: np.ndarray) -> float:
        ref = self.S @ global_flat
        diffs = [float(np.sum((sk - ref) ** 2)) for sk in sketches]
        return float(np.mean(diffs)) if diffs else 0.0


def compute_meta_state(
    drift_theta: float,
    drift_psi: float,
    chi: float,
    rho_ul: float,
    tau_prev: int,
    cfg: dict,
) -> np.ndarray:
    m = cfg["agents"]["meta_dqn"]
    c_d = m["drift_normalization"]
    c_chi = m["env_drift_normalization"]
    tau_max = max(m["actions"])
    return np.array(
        [
            drift_theta / (drift_theta + c_d),
            drift_psi / (drift_psi + c_d),
            chi / (chi + c_chi),
            np.clip(rho_ul, 0.0, 1.0),
            tau_prev / tau_max,
        ],
        dtype=np.float32,
    )
