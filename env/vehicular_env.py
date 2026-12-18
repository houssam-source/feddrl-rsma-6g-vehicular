import numpy as np

from .aoi import AoITracker
from .channel import MmWaveChannel
from .phy import PhysicalLayer


class VehicularRSMAEnv:
    def __init__(
        self,
        cfg: dict,
        n_urllc: int | None = None,
        n_embb: int | None = None,
        mode: str = "rsma",
        calibration=None,
        seed: int = 0,
    ):
        self.cfg = cfg
        self.K_U = cfg["system"]["n_urllc"] if n_urllc is None else n_urllc
        self.K_E = cfg["system"]["n_embb"] if n_embb is None else n_embb
        self.K = self.K_U + self.K_E
        self.B = cfg["system"]["n_rb_total"] - cfg["system"]["n_rb_reserved"]
        self.N_RF = cfg["system"]["N_RF"]
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.calibration = calibration

        self.channel = MmWaveChannel(cfg, self.K_U, self.K_E, self.rng)
        self.phy = PhysicalLayer(
            cfg, self.K, self.K_U, self.channel.B_rb, self.channel.noise_var, mode=mode
        )
        self.aoi = AoITracker(self.K, self.K_U, cfg)

        self.p_max = self.phy.p_max
        self.b_max_user = cfg["constraints"]["b_max_per_user"]
        self.u_max_rb = cfg["constraints"]["u_max_per_rb"]
        self.e_max_rb = cfg["constraints"]["e_max_per_rb"]
        self.vp_stream = cfg["constraints"]["virtual_power_per_stream_w"]
        self.max_dqn_actions = self.B * self.K + 1
        self.stop_action = self.B * self.K

        c = cfg["agents"]
        from agents.belief import SharedBelief
        bcfg = c.get("shared_belief", {})
        self.use_belief = bool(bcfg.get("enabled", False))
        self.belief = SharedBelief(self.K, self.K_U, decay=float(bcfg.get("ema_decay", 0.9)))
        self.belief_dim = int(bcfg.get("dim", 4)) if self.use_belief else 0

        B_, K_, N_, NRF_ = self.B, self.K, cfg["system"]["N_antennas"], self.N_RF
        self.phi_dim = N_ * NRF_
        self.act_dim = self.phi_dim + 1 + B_ * (1 + K_) + B_ * K_
        self.dqn_state_dim = 16 + 3 * K_ + B_ * K_ + 1 + self.belief_dim
        self.ddpg_state_dim = 16 + B_ * K_ + 2 * K_ + self.act_dim + self.belief_dim

        self.weights = np.array(cfg["objective"]["weights"][cfg["objective"]["default_operating_point"]], dtype=np.float64)
        self.r_min_state_scale = cfg["objective"]["r_min_state_scale_bps_hz"]
        self.qos_penalty_mode = cfg["objective"]["qos_penalty_mode"]
        self.dqn_cfg = cfg["agents"]["dqn"]

        self.x = np.zeros((self.B, self.K), dtype=np.float64)
        self.p_rem = 1.0
        self.prev_raw_action = np.zeros(self.act_dim, dtype=np.float64)
        self.last_action = np.zeros((self.phi_dim + 1 + B_ * (1 + K_) + B_ * K_,), dtype=np.float64)
        self.t = 0

    def set_weights(self, weights):
        w = np.asarray(weights, dtype=np.float64)
        assert w.shape == (3,) and np.all(w >= 0) and abs(np.sum(w) - 1.0) < 1e-6
        self.weights = w

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.channel.reset(self.rng)
        else:
            self.channel.reset(self.rng)
        self.aoi.reset(self.rng)
        self.belief.reset()
        self.x = np.zeros((self.B, self.K), dtype=np.float64)
        self.p_rem = 1.0
        self.prev_raw_action = np.zeros(self.act_dim, dtype=np.float64)
        self.t = 0
        return self.observe()

    def get_z_csi(self) -> np.ndarray:
        vec = self.channel.vectorized_real()
        if self.calibration is not None:
            return self.calibration.transform_csi(vec)
        return np.zeros(16, dtype=np.float64)

    def speeds_norm(self) -> np.ndarray:
        return self.channel.speed_kmh / self.cfg["system"]["max_speed_kmh"]

    def rmin_norm(self) -> np.ndarray:
        return self.phy.r_min_bps_hz / self.r_min_state_scale

    def aoi_norm(self) -> np.ndarray:
        return self.aoi.normalized()

    def observe(self):
        return {
            "z_csi": self.get_z_csi(),
            "speeds": self.speeds_norm(),
            "aoi": self.aoi_norm(),
            "rmin": self.rmin_norm(),
            "H": self.channel.H.transpose(1, 0, 2).copy(),
        }

    def dqn_state(self, x_partial: np.ndarray, p_rem: float) -> np.ndarray:
        obs = self.observe()
        parts = [
            obs["z_csi"],
            obs["speeds"],
            obs["aoi"],
            obs["rmin"],
            x_partial.ravel(),
            [p_rem],
        ]
        if self.use_belief:
            parts.append(self.belief.vector(self))
        return np.concatenate(parts).astype(np.float32)

    def ddpg_state(self, x: np.ndarray) -> np.ndarray:
        obs = self.observe()
        parts = [
            obs["z_csi"],
            x.ravel(),
            obs["aoi"],
            obs["rmin"],
            self.prev_raw_action,
        ]
        if self.use_belief:
            parts.append(self.belief.vector(self))
        return np.concatenate(parts).astype(np.float32)

    def dqn_action_mask(self, x_partial: np.ndarray, p_rem: float) -> np.ndarray:
        mask = np.zeros(self.max_dqn_actions, dtype=bool)
        user_counts = x_partial.sum(axis=0)
        rb_counts = x_partial.sum(axis=1)
        u_counts = x_partial[:, : self.K_U].sum(axis=1) if self.K_U > 0 else np.zeros(self.B)
        e_counts = x_partial[:, self.K_U :].sum(axis=1) if self.K_E > 0 else np.zeros(self.B)
        p_ok = p_rem >= (self.vp_stream / self.p_max) - 1e-12

        for b in range(self.B):
            if rb_counts[b] >= self.N_RF - 1 or not p_ok:
                continue
            for k in range(self.K):
                if x_partial[b, k] > 0 or user_counts[k] >= self.b_max_user:
                    continue
                if k < self.K_U:
                    if u_counts[b] >= self.u_max_rb:
                        continue
                else:
                    if e_counts[b] >= self.e_max_rb:
                        continue
                mask[b * self.K + k] = True
        mask[self.stop_action] = True
        return mask

    def apply_dqn_action(self, x_partial: np.ndarray, p_rem: float, action: int):
        if action == self.stop_action:
            return x_partial, p_rem, True
        b, k = divmod(int(action), self.K)
        x_new = x_partial.copy()
        x_new[b, k] = 1.0
        p_new = max(0.0, p_rem - self.vp_stream / self.p_max)
        return x_new, p_new, False

    def map_action(self, raw_vec: np.ndarray) -> dict:
        B, K = self.B, self.K
        i = 0
        phi = raw_vec[i : i + self.phi_dim].reshape(self.cfg["system"]["N_antennas"], self.N_RF)
        i += self.phi_dim
        p_total = raw_vec[i]
        i += 1
        p_rest = raw_vec[i : i + B * (1 + K)].reshape(B, 1 + K)
        i += B * (1 + K)
        c_rate = raw_vec[i : i + B * K].reshape(B, K)
        scale_p = self.cfg["agents"]["ddpg"]["power_logit_scale"]
        scale_c = self.cfg["agents"]["ddpg"]["rate_logit_scale"]
        return {
            "phi": phi,
            "p_total": p_total,
            "p_common": p_rest[:, 0] * scale_p,
            "p_private": p_rest[:, 1:] * scale_p,
            "c_rate": c_rate * scale_c,
        }

    def flatten_mapped_action(self, mapped: dict) -> np.ndarray:
        return np.concatenate(
            [
                mapped["phi"].ravel(),
                [mapped["p_total"]],
                np.stack([mapped["p_common"], mapped["p_private"]], axis=1).ravel(),
                mapped["c_rate"].ravel(),
            ]
        )

    def _normalize_objective(self, se: float, ee: float, mean_aoi: float):
        if self.calibration is None:
            return 1.0, 1.0, 0.0
        a = self.calibration.anchors
        r_t = np.clip((se - a["R_min"]) / (a["R_max"] - a["R_min"]), 0.0, 1.0)
        e_t = np.clip((ee - a["eta_min"]) / (a["eta_max"] - a["eta_min"]), 0.0, 1.0)
        d_t = np.clip((mean_aoi - a["delta_min"]) / (a["delta_max"] - a["delta_min"]), 0.0, 1.0)
        return float(r_t), float(e_t), float(d_t)

    def qos_shortfall(self, R_user: np.ndarray, sched: np.ndarray) -> float:
        shortfall = np.maximum(self.phy.r_min_bps_hz - R_user, 0.0) * sched
        if self.qos_penalty_mode == "relative":
            shortfall = shortfall / np.maximum(self.phy.r_min_bps_hz, 1e-9)
        return float(np.sum(shortfall))

    def execute(self, x: np.ndarray, raw_action_vec: np.ndarray):
        self.x = x.copy()
        mapped = self.map_action(raw_action_vec)
        H_rb = self.channel.H.transpose(1, 0, 2)
        tx = self.phy.map_continuous_action(mapped, self.x, H_rb)
        metrics = self.phy.evaluate(H_rb, self.x, tx)

        aoi_before = self.aoi.mean_urllc()
        self.aoi.update(metrics["u_k"])
        self.belief.update(metrics["u_k"])
        aoi_after = self.aoi.mean_urllc()

        r_t, e_t, d_t = self._normalize_objective(metrics["SE"], metrics["EE"], aoi_after)
        utility = float(np.dot(self.weights, [r_t, e_t, -d_t]))
        shortfall = self.qos_shortfall(metrics["R_user"], metrics["sched"])

        n_idle = metrics["n_idle_rb"]
        has_unscheduled = bool(np.any(~metrics["sched"]))
        idle_pen = n_idle if has_unscheduled else 0.0

        r_dqn = utility - self.dqn_cfg["lambda_q"] * shortfall - self.dqn_cfg["lambda_i"] * idle_pen
        r_ddpg = utility - self.dqn_cfg["lambda_q"] * shortfall

        metrics.update(
            {
                "R_tilde": r_t,
                "EE_tilde": e_t,
                "AoI_tilde": d_t,
                "mean_aoi_before": aoi_before,
                "mean_aoi": aoi_after,
                "utility": utility,
                "qos_shortfall": shortfall,
                "r_dqn": float(r_dqn),
                "r_ddpg": float(r_ddpg),
                "mapped": mapped,
                "tx": tx,
            }
        )
        self.prev_raw_action = np.clip(raw_action_vec, -1.0, 1.0).copy()
        self.channel.step()
        self.t += 1
        return metrics

    def heuristic_equal_split(self, x: np.ndarray, equal_power: bool = True):
        mask = np.zeros((self.B, 1 + self.K), dtype=bool)
        mask[:, 0] = (x.sum(axis=1) > 0) & (self.mode == "rsma")
        mask[:, 1:] = x > 0
        raw = np.zeros(self.act_dim, dtype=np.float64)
        raw[self.phi_dim] = 4.0 if equal_power else 0.0
        rest = raw[self.phi_dim + 1 : self.phi_dim + 1 + self.B * (1 + self.K)].reshape(self.B, 1 + self.K)
        if not equal_power:
            rest[:] = self.rng.uniform(-0.5, 0.5, size=rest.shape) / self.cfg["agents"]["ddpg"]["power_logit_scale"]
        return raw
