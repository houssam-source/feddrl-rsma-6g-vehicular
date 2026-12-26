import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class CalibrationData:
    anchors: dict
    pca_mean: np.ndarray
    pca_components: np.ndarray
    pca_scale: np.ndarray
    n_samples: int
    split: str = "train_calibration"

    def transform_csi(self, vec: np.ndarray) -> np.ndarray:
        z = (vec - self.pca_mean) @ self.pca_components.T
        return (z / self.pca_scale).astype(np.float64)

    def save(self, path: str | Path):
        import os
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        uid = f"{os.getpid()}-{time.time_ns()}"
        npz_tmp = path.with_suffix(f".npz.{uid}.tmp")
        json_tmp = path.with_suffix(f".json.{uid}.tmp")
        with open(npz_tmp, "wb") as f:
            np.savez(
                f,
                pca_mean=self.pca_mean,
                pca_components=self.pca_components,
                pca_scale=self.pca_scale,
            )
        meta = {"anchors": self.anchors, "n_samples": self.n_samples, "split": self.split}
        json_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(npz_tmp, path.with_suffix(".npz"))
        os.replace(json_tmp, path.with_suffix(".json"))

    @classmethod
    def load(cls, path: str | Path):
        path = Path(path)
        arr = np.load(path.with_suffix(".npz"))
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return cls(
            anchors=meta["anchors"],
            pca_mean=arr["pca_mean"],
            pca_components=arr["pca_components"],
            pca_scale=arr["pca_scale"],
            n_samples=meta["n_samples"],
            split=meta["split"],
        )


def fit_pca(X: np.ndarray, n_components: int):
    mean = X.mean(axis=0)
    Xc = X - mean
    M = X.shape[0]
    gram = Xc @ Xc.T
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order[:n_components]], 1e-12)
    eigvecs = eigvecs[:, order[:n_components]]
    components = (eigvecs.T @ Xc) / np.sqrt(M * eigvals[:, None])
    scale = np.sqrt(eigvals / M)
    return mean, components, scale


def calibrate_environment(cfg: dict, n_urllc: int, n_embb: int, seed: int, out_dir: str | Path | None = None) -> CalibrationData:
    from .vehicular_env import VehicularRSMAEnv

    cal_cfg = cfg["calibration"]
    env = VehicularRSMAEnv(cfg, n_urllc=n_urllc, n_embb=n_embb, mode="rsma", calibration=None, seed=seed + 10007)
    rng = np.random.default_rng(seed + 20011)
    env.reset()

    se_list, ee_list, aoi_list, csi_list = [], [], [], []
    n_steps = cal_cfg["n_calibration_steps"]
    for _ in range(n_steps):
        csi_list.append(env.channel.vectorized_real())
        x = np.zeros((env.B, env.K), dtype=np.float64)
        p_rem = 1.0
        mask = env.dqn_action_mask(x, p_rem)
        # Randomized feasible calibration policy covering diverse schedules
        max_assign = int(rng.integers(1, env.B * (env.N_RF - 1) + 1))
        for step_a in range(max_assign):
            cand = np.flatnonzero(mask[:-1])
            if cand.size == 0 or (step_a > 0 and rng.random() < 0.25):
                break
            act = int(rng.choice(cand))
            x, p_rem, done = env.apply_dqn_action(x, p_rem, act)
            if done:
                break
            mask = env.dqn_action_mask(x, p_rem)

        raw = env.heuristic_equal_split(x, equal_power=bool(rng.random() < 0.5))
        raw[: env.phi_dim] = rng.uniform(-1.0, 1.0, size=env.phi_dim)
        raw[env.phi_dim] = rng.uniform(-1.5, 1.5)
        m = env.execute(x, raw)
        se_list.append(m["SE"])
        ee_list.append(m["EE"])
        aoi_list.append(m["mean_aoi"])

    lo = cal_cfg["anchor_low_pct"]
    hi = cal_cfg["anchor_high_pct"]
    floor = cal_cfg["min_anchor_span"]

    def make_anchor(vals):
        vmin = float(np.percentile(vals, lo))
        vmax = float(np.percentile(vals, hi))
        if vmax - vmin < floor:
            vmax = vmin + floor
        return vmin, vmax

    r_min, r_max = make_anchor(se_list)
    e_min, e_max = make_anchor(ee_list)
    d_min, d_max = make_anchor(aoi_list)
    anchors = {
        "R_min": r_min,
        "R_max": r_max,
        "eta_min": e_min,
        "eta_max": e_max,
        "delta_min": d_min,
        "delta_max": d_max,
        "se_definition": cfg["objective"]["se_definition"],
    }
    mean, comps, scale = fit_pca(np.asarray(csi_list), cal_cfg["pca_components"])
    cal = CalibrationData(anchors=anchors, pca_mean=mean, pca_components=comps, pca_scale=scale, n_samples=n_steps)
    if out_dir is not None:
        cal.save(Path(out_dir) / "calibration")
    return cal
