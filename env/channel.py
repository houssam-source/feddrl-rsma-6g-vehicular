import numpy as np
from scipy.special import j0

C0 = 299792458.0
KB = 1.380649e-23


class MmWaveChannel:
    def __init__(self, cfg: dict, n_urllc: int, n_embb: int, rng: np.random.Generator):
        self.cfg = cfg
        self.sys = cfg["system"]
        self.ch = cfg["channel"]
        self.K = n_urllc + n_embb
        self.K_U = n_urllc
        self.K_E = n_embb
        self.N = self.sys["N_antennas"]
        self.B = self.sys["n_rb_total"] - self.sys["n_rb_reserved"]
        self.L = self.ch["L_paths"]
        self.rng = rng

        fc = self.sys["carrier_freq_hz"]
        self.Tm = self.sys["mini_slot_duration_s"]
        self.r0 = self.ch["r0_m"]
        self.alpha_pl = self.ch["path_loss_exponent"]
        mode = self.ch["beta0_mode"]
        if self.ch["beta0_override"] is not None:
            self.beta0 = float(self.ch["beta0_override"])
        elif mode == "free_space_at_r0":
            self.beta0 = (C0 / (4.0 * np.pi * fc * self.r0)) ** 2
        elif mode == "free_space_1m":
            self.beta0 = (C0 / (4.0 * np.pi * fc * 1.0)) ** 2
        else:
            raise ValueError(f"Unknown beta0_mode: {mode}")

        n_rb_total = self.sys["n_rb_total"]
        if self.sys["rb_bandwidth_mode"] == "total_over_all_rbs":
            self.B_rb = self.sys["total_bandwidth_hz"] / n_rb_total
        elif self.sys["rb_bandwidth_mode"] == "total_over_data_rbs":
            self.B_rb = self.sys["total_bandwidth_hz"] / self.B
        else:
            raise ValueError(f"Unknown rb_bandwidth_mode: {self.sys['rb_bandwidth_mode']}")

        nf_lin = 10.0 ** (self.ch["noise_figure_db"] / 10.0)
        self.noise_var = KB * self.ch["noise_temperature_k"] * self.B_rb * nf_lin

        self.ant_idx = np.arange(self.N, dtype=np.float64)
        self._spread_rad = np.deg2rad(self.ch["scattered_angle_spread_deg"])
        self.reset(rng)

    def reset(self, rng: np.random.Generator):
        self.rng = rng
        K, B, L = self.K, self.B, self.L
        vmin = self.ch["speed_min_kmh"] / 3.6
        vmax = self.ch["speed_max_kmh"] / 3.6
        self.speed_ms = rng.uniform(vmin, vmax, size=K)
        self.speed_kmh = self.speed_ms * 3.6

        fc = self.sys["carrier_freq_hz"]
        self.f_doppler = fc * self.speed_ms / C0
        arg = 2.0 * np.pi * self.f_doppler * self.Tm
        self.rho = j0(arg)
        self.t_coh = 0.423 / np.maximum(self.f_doppler, 1e-9)

        self.x_pos = rng.uniform(
            -self.ch["road_half_length_m"], self.ch["road_half_length_m"], size=K
        )
        lat = rng.uniform(
            self.ch["lateral_offset_min_m"], self.ch["lateral_offset_max_m"], size=K
        )
        self.y_pos = lat * rng.choice([-1.0, 1.0], size=K)
        self.shadow_db = rng.normal(0.0, self.ch["shadowing_std_db"], size=K)
        self.scatter_offset = np.zeros((K, L), dtype=np.float64)
        if L > 1:
            self.scatter_offset[:, 1:] = rng.uniform(
                -self._spread_rad, self._spread_rad, size=(K, L - 1)
            )

        self.alpha = self._cn((K, B, L))
        if self.ch["los_rician_k"] > 0:
            k_ric = self.ch["los_rician_k"]
            self.alpha[:, :, 0] = np.sqrt(k_ric / (k_ric + 1.0)) + np.sqrt(
                1.0 / (k_ric + 1.0)
            ) * self.alpha[:, :, 0]

        self.distance = np.sqrt(self.x_pos**2 + self.y_pos**2)
        self.beta = self._compute_beta()
        self.H = np.zeros((K, B, self.N), dtype=np.complex128)
        self._update_channels()

    def _cn(self, shape):
        return (self.rng.standard_normal(shape) + 1j * self.rng.standard_normal(shape)) / np.sqrt(2.0)

    def _compute_beta(self):
        path_loss = (self.distance / self.r0) ** (-self.alpha_pl)
        shadow = 10.0 ** (-self.shadow_db / 10.0)
        return self.beta0 * path_loss * shadow

    def _update_channels(self):
        K, B, L, N = self.K, self.B, self.L, self.N
        sin_los = np.clip(self.y_pos / np.maximum(self.distance, 1e-6), -0.9999, 0.9999)
        sin_theta = np.clip(sin_los[:, None] + self.scatter_offset, -0.9999, 0.9999)
        phase = np.pi * sin_theta[:, :, None] * self.ant_idx[None, None, :]
        steering = np.exp(1j * phase) / np.sqrt(N)
        scale = np.sqrt(N * self.beta / L)[:, None, None, None]
        self.H = np.sum(scale * self.alpha[:, :, :, None] * steering[:, None, :, :], axis=2)

    def step(self):
        self.x_pos = self.x_pos + self.speed_ms * self.Tm
        if self.ch["wrap_trajectory"]:
            half = self.ch["road_half_length_m"]
            self.x_pos = ((self.x_pos + half) % (2.0 * half)) - half
        rho_s = self.ch["shadowing_ar1"]
        innov = self.rng.normal(0.0, self.ch["shadowing_std_db"], size=self.K)
        self.shadow_db = rho_s * self.shadow_db + np.sqrt(1.0 - rho_s**2) * innov

        self.distance = np.sqrt(self.x_pos**2 + self.y_pos**2)
        self.beta = self._compute_beta()

        r = self.rho[:, None, None]
        eps = self._cn((self.K, self.B, self.L))
        self.alpha = r * self.alpha + np.sqrt(1.0 - r**2) * eps
        if self.ch["los_rician_k"] > 0:
            k_ric = self.ch["los_rician_k"]
            self.alpha[:, :, 0] = (
                r[:, :, 0] * self.alpha[:, :, 0]
                + np.sqrt(k_ric / (k_ric + 1.0)) * (1.0 - r[:, :, 0])
                + np.sqrt(1.0 - r[:, :, 0] ** 2) * np.sqrt(1.0 / (k_ric + 1.0)) * eps[:, :, 0]
            )
        self._update_channels()
        return self.H

    def vectorized_real(self) -> np.ndarray:
        h = self.H.transpose(1, 0, 2).ravel()
        return np.concatenate([h.real, h.imag])

    def summary_stats(self) -> np.ndarray:
        pwr = np.mean(np.abs(self.H) ** 2, axis=(1, 2))
        return np.array(
            [
                np.mean(pwr),
                np.std(pwr),
                np.mean(self.distance),
                np.std(self.distance),
                np.mean(self.speed_kmh),
                np.mean(self.f_doppler),
                np.mean(self.t_coh),
                np.mean(self.beta),
            ],
            dtype=np.float64,
        )
