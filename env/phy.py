import numpy as np
from scipy.special import ndtri

LOG2E = 1.0 / np.log(2.0)


def sigmoid(z):
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.clip(z, -80, 80))), np.exp(np.clip(z, -80, 80)) / (1.0 + np.exp(np.clip(z, -80, 80))))


def softmax_masked(logits: np.ndarray, mask: np.ndarray, axis: int = -1) -> np.ndarray:
    masked = np.where(mask, logits, -1e30)
    max_l = np.max(masked, axis=axis, keepdims=True)
    exp_l = np.where(mask, np.exp(masked - max_l), 0.0)
    denom = np.sum(exp_l, axis=axis, keepdims=True)
    return np.where(denom > 0, exp_l / np.maximum(denom, 1e-30), 0.0)


def fbl_rate(gamma: np.ndarray, n: np.ndarray, eps: np.ndarray) -> np.ndarray:
    gamma = np.maximum(gamma, 0.0)
    dispersion = (1.0 - 1.0 / (1.0 + gamma) ** 2) * (LOG2E**2)
    q_inv = ndtri(1.0 - eps)
    rate = np.log2(1.0 + gamma) - np.sqrt(dispersion / np.maximum(n, 1.0)) * q_inv
    return np.maximum(rate, 0.0)


def blocklengths(cfg: dict, B_rb: float) -> tuple[float, float]:
    fbl = cfg["fbl"]
    n_sc = np.floor(B_rb / fbl["subcarrier_spacing_hz"])
    base = n_sc * fbl["ofdm_symbols_per_mini_slot"] * (1.0 - fbl["overhead_fraction"])
    n_u = max(1.0, base * fbl["mini_slots_per_decision_urllc"])
    n_e = max(1.0, base * fbl["mini_slots_per_decision_embb"])
    return float(n_u), float(n_e)


class PhysicalLayer:
    def __init__(self, cfg: dict, K: int, K_U: int, B_rb: float, noise_var: float, mode: str = "rsma"):
        self.cfg = cfg
        self.K = K
        self.K_U = K_U
        self.B = cfg["system"]["n_rb_total"] - cfg["system"]["n_rb_reserved"]
        self.N = cfg["system"]["N_antennas"]
        self.N_RF = cfg["system"]["N_RF"]
        self.B_rb = B_rb
        self.noise_var = noise_var
        self.mode = mode
        self.mu = cfg["phy"]["rzf_regularization"]
        self.p_max = 10.0 ** ((cfg["phy"]["p_max_dbm"] - 30.0) / 10.0)
        self.sic_residual = cfg["phy"]["sic_residual_fraction"]

        self.n_u, self.n_e = blocklengths(cfg, B_rb)
        self.eps_u = cfg["fbl"]["epsilon_urllc"]
        self.eps_e = cfg["fbl"]["epsilon_embb"]
        self.common_embb_shannon = cfg["fbl"]["common_embb_shannon"]

        pw = cfg["power"]
        self.fixed_power = (
            self.N_RF * pw["p_rf_w"] + self.N * self.N_RF * pw["p_ps_w"] + pw["p_bb_w"]
        )
        self.inv_eta_pa = 1.0 / pw["eta_pa"]

        self.r_min_bps_hz = np.zeros(K, dtype=np.float64)
        bw_mhz = self.B_rb / 1e6
        self.r_min_bps_hz[:K_U] = cfg["constraints"]["r_min_urllc_mbps"] / bw_mhz
        self.r_min_bps_hz[K_U:] = cfg["constraints"]["r_min_embb_mbps"] / bw_mhz
        self.eye_k = np.eye(K, dtype=np.float64)

    def map_continuous_action(
        self,
        raw_action: dict,
        x: np.ndarray,
        H: np.ndarray,
    ):
        B, K, N_RF = self.B, self.K, self.N_RF
        phi = np.pi * np.tanh(raw_action["phi"])
        A = np.exp(1j * phi) / np.sqrt(self.N)

        p_max = self.p_max * float(sigmoid(raw_action["p_total"]))
        # Eq. (52): softmax over ALL active common and private streams across all RBs
        stream_mask = np.zeros((B, 1 + K), dtype=bool)
        stream_mask[:, 0] = (x.sum(axis=1) > 0) & (self.mode == "rsma")
        stream_mask[:, 1:] = x > 0
        logits = np.concatenate([raw_action["p_common"][:, None], raw_action["p_private"]], axis=1)
        split = softmax_masked(logits.ravel(), stream_mask.ravel(), axis=0).reshape(B, 1 + K)
        P_common = p_max * split[:, 0]
        P_private = p_max * split[:, 1:]

        beams = self.compute_beams(A, H, x)
        sinr_c, sinr_p = self.compute_sinrs(H, x, P_common, P_private, beams)
        rates = self.compute_rates(sinr_c, sinr_p, x)

        if self.mode == "rsma":
            rate_logits = raw_action["c_rate"] * 1.0
            c_split = softmax_masked(rate_logits, x > 0, axis=1)
            C_alloc = rates["R_c_rb"][:, None] * c_split * x
            C_alloc = np.minimum(C_alloc, rates["R_c_rb"][:, None] * x)
        else:
            C_alloc = np.zeros((B, K), dtype=np.float64)

        return {
            "A": A,
            "phi": phi,
            "P_use": p_max,
            "P_common": P_common,
            "P_private": P_private,
            "C_alloc": C_alloc,
            "beams": beams,
            "sinr_c": sinr_c,
            "sinr_p": sinr_p,
            "rates": rates,
        }

    def compute_beams(self, A: np.ndarray, H: np.ndarray, x: np.ndarray):
        # H: (B, K, N), A: (N, N_RF), x: (B, K)
        B, K, N_RF = self.B, self.K, self.N_RF
        active = x > 0
        # h_k^H A -> (B, K, N_RF)
        Heff_full = np.einsum("bkn,nr->bkr", H.conj(), A)
        Heff = np.where(active[:, :, None], Heff_full, 0.0)

        # Eq. (13): D_p = Heff^H (Heff Heff^H + mu I)^{-1}.
        # M = Heff Heff^H + mu I is Hermitian => D_p^H = M^{-1} Heff.
        gram = Heff @ Heff.conj().transpose(0, 2, 1)
        gram_reg = gram + self.mu * np.eye(K, dtype=np.complex128)[None, :, :]
        Dp_h = np.linalg.solve(gram_reg, Heff)  # (B, K, N_RF), row k = conj(d_{p,k})

        # Eq. (14): common digital beam
        y_sum = np.sum(np.where(active[:, :, None], Heff_full.conj(), 0.0), axis=1)  # (B, N_RF)
        y_norm = np.linalg.norm(y_sum, axis=1, keepdims=True)
        dc = np.where(y_norm > 1e-15, y_sum / np.maximum(y_norm, 1e-15), 0.0)

        # Eq. (15): effective normalized beams
        wc_raw = np.einsum("nr,br->bn", A, dc)
        wc_norm = np.linalg.norm(wc_raw, axis=1, keepdims=True)
        wc = np.where(wc_norm > 1e-15, wc_raw / np.maximum(wc_norm, 1e-15), 0.0)

        wp_raw = np.einsum("nr,bkr->bkn", A, Dp_h.conj())
        wp_norm = np.linalg.norm(wp_raw, axis=2, keepdims=True)
        wp = np.where(wp_norm > 1e-15, wp_raw / np.maximum(wp_norm, 1e-15), 0.0)
        wp = np.where(active[:, :, None], wp, 0.0)

        return {"wc": wc, "wp": wp, "Dp": Dp_h.conj().transpose(0, 2, 1), "dc": dc, "Heff": Heff}

    def compute_sinrs(
        self,
        H: np.ndarray,
        x: np.ndarray,
        P_common: np.ndarray,
        P_private: np.ndarray,
        beams: dict,
    ):
        B, K = self.B, self.K
        active = x > 0
        wc, wp = beams["wc"], beams["wp"]

        if self.mode == "rsma":
            # Eq. (18): common-stream SINR
            hc_wc = np.einsum("bkn,bn->bk", H.conj(), wc)
            Gc = np.abs(hc_wc) ** 2
            # |h_k^H w_{p,j}|^2 -> (B, K_rx, K_beam)
            hc_wp = np.einsum("bkn,bjn->bkj", H.conj(), wp)
            Gp = np.abs(hc_wp) ** 2
            priv_interf_c = np.sum(P_private[:, None, :] * Gp, axis=2)
            sinr_c = (P_common[:, None] * Gc) / (priv_interf_c + self.noise_var)
            sinr_c = np.where(active, sinr_c, 0.0)

            # Eq. (19): private-stream SINR after one SIC stage
            off_diag = 1.0 - self.eye_k[None, :, :]
            priv_interf_p = np.sum(P_private[:, None, :] * Gp * off_diag, axis=2)
            if self.sic_residual > 0:
                priv_interf_p = priv_interf_p + self.sic_residual * P_common[:, None] * Gc
            own_gain = np.diagonal(Gp, axis1=1, axis2=2)
            sinr_p = (P_private * own_gain) / (priv_interf_p + self.noise_var)
            sinr_p = np.where(active, sinr_p, 0.0)
            return sinr_c, sinr_p

        elif self.mode == "noma":
            hc_wp = np.einsum("bkn,bjn->bkj", H.conj(), wp)
            Gp = np.abs(hc_wp) ** 2
            own_gain = np.diagonal(Gp, axis1=1, axis2=2)
            # Ascending channel-gain SIC ordering per RB (weak decodes first, strong performs SIC)
            order = np.argsort(own_gain, axis=1)  # ascending: col 0 weakest
            sinr_p = np.zeros((B, K), dtype=np.float64)
            for b in range(B):
                idx = order[b]
                for rank, k in enumerate(idx):
                    if not active[b, k]:
                        continue
                    stronger = idx[rank + 1 :]
                    stronger = stronger[active[b, stronger]]
                    interf = np.sum(P_private[b, stronger]) * own_gain[b, k]
                    sinr_p[b, k] = (P_private[b, k] * own_gain[b, k]) / (interf + self.noise_var)
            sinr_c = np.zeros((B, K), dtype=np.float64)
            return sinr_c, sinr_p

        raise ValueError(f"Unknown PHY mode: {self.mode}")

    def compute_rates(self, sinr_c: np.ndarray, sinr_p: np.ndarray, x: np.ndarray):
        B, K = self.B, self.K
        active = x > 0
        # Private rates (Eqs. 20-21, 26)
        R_p = np.zeros((B, K), dtype=np.float64)
        R_p[:, self.K_U :] = np.log2(1.0 + sinr_p[:, self.K_U :])
        if self.K_U > 0:
            R_p[:, : self.K_U] = fbl_rate(sinr_p[:, : self.K_U], self.n_u, self.eps_u)
        R_p = np.where(active, R_p, 0.0)

        # Common rates (Eqs. 23-24)
        R_c_user = np.zeros((B, K), dtype=np.float64)
        R_c_rb = np.zeros(B, dtype=np.float64)
        n_c = np.zeros(B, dtype=np.float64)
        eps_c = np.zeros(B, dtype=np.float64)
        if self.mode == "rsma":
            for b in range(B):
                users = np.flatnonzero(active[b])
                if users.size == 0:
                    continue
                has_urllc = np.any(users < self.K_U)
                if has_urllc or not self.common_embb_shannon:
                    ns = np.where(users < self.K_U, self.n_u, self.n_e)
                    epss = np.where(users < self.K_U, self.eps_u, self.eps_e)
                    n_cb = float(np.min(ns))
                    eps_cb = float(np.min(epss))
                    R_c_user[b, users] = fbl_rate(sinr_c[b, users], n_cb, eps_cb)
                    n_c[b], eps_c[b] = n_cb, eps_cb
                else:
                    R_c_user[b, users] = np.log2(1.0 + sinr_c[b, users])
                    n_c[b], eps_c[b] = self.n_e, self.eps_e
                R_c_rb[b] = float(np.min(R_c_user[b, users]))

        return {"R_p": R_p, "R_c_user": R_c_user, "R_c_rb": R_c_rb, "n_c": n_c, "eps_c": eps_c}

    def evaluate(self, H: np.ndarray, x: np.ndarray, tx: dict):
        B, K = self.B, self.K
        rates = tx["rates"]
        R_p = rates["R_p"]
        C_alloc = tx["C_alloc"]
        R_c_rb = rates["R_c_rb"]

        common_sum = np.sum(C_alloc, axis=1)
        c_feasible = common_sum <= R_c_rb + 1e-9
        C_alloc = np.where(c_feasible[:, None], C_alloc, 0.0)

        # Eqs. (27)-(28)
        R_user = np.sum(x * (C_alloc + R_p), axis=0)
        C_sum = float(np.sum(self.B_rb * np.sum(x * (C_alloc + R_p), axis=1)))
        R_sum = float(np.sum(R_user))
        se = C_sum / self.cfg["system"]["total_bandwidth_hz"]
        if self.cfg["objective"]["se_definition"] == "sum_rate":
            se = R_sum

        # Eq. (29): uRLLC success indicator
        qos_ok = (C_alloc + R_p) >= self.r_min_bps_hz[None, :]
        u_kb = (
            (x > 0)
            & c_feasible[:, None]
            & qos_ok
        )
        u_k = (np.sum(u_kb.astype(np.int32), axis=0) >= 1).astype(np.float64)
        u_k[self.K_U :] = 0.0

        # Eqs. (34), EE
        P_rad = float(np.sum(tx["P_common"] + np.sum(tx["P_private"], axis=1)))
        P_tot = self.inv_eta_pa * P_rad + self.fixed_power
        ee = C_sum / max(P_tot, 1e-12)

        sched = x.sum(axis=0) > 0
        qos_viol = sched & (R_user < self.r_min_bps_hz - 1e-12)
        n_sched = int(np.sum(sched))
        qos_viol_rate = float(np.sum(qos_viol) / n_sched) if n_sched > 0 else 0.0

        n_idle = int(np.sum(x.sum(axis=1) == 0))

        return {
            "R_user": R_user,
            "R_sum": R_sum,
            "C_sum": C_sum,
            "SE": se,
            "EE": ee,
            "P_rad": P_rad,
            "P_tot": P_tot,
            "u_k": u_k,
            "u_kb": u_kb,
            "sched": sched,
            "qos_viol": qos_viol,
            "qos_viol_rate": qos_viol_rate,
            "n_sched": n_sched,
            "n_idle_rb": n_idle,
            "c_feasible": c_feasible,
        }
