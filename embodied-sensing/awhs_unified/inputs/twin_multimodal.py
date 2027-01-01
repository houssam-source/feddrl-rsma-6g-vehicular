"""Physics-grounded multi-modal Digital Twin generator (provenance tag:
'physics_simulated_digital_twin').

World model
-----------
- N agents fly lanes at fixed altitude with velocity; links are agent<->fusion-
  point (ground BS) mmWave at 28 GHz.
- Spatially-correlated BLOCKAGE WAVES (moving Gaussian attenuation fields)
  decide per-slot ground truth: slant path intersected by a wave core ->
  'blocked'; a scatterer that moved within the last `dwell` slots ->
  'scatterer_moved'; else 'los'.
- RF: log-distance path loss (n configurable) + blockage shadowing +
  Rician/Rayleigh fading (K-factor by state) + Doppler by radial velocity.
- Camera: renders a 32x32 oblique view (lane corridor, blockage ellipse,
  scatterer markers, pose marker) with sensor noise -- NOT photoreal; the
  report states this explicitly and never labels it real imagery.

The EM-consistency helper (`physics_signature`) is what the arbiter uses as
its forward model: given a claimed hypothesis it returns the expected
feature means, enabling A_phys violation scoring without sim/fusion's
oracle-style p_detect/p_accuse dice.
"""
from __future__ import annotations

import numpy as np

HYP = ("los", "blocked", "scatterer_moved")

# physics constants (28 GHz mmWave)
C_KMS = 299792.458          # light speed km/s
FREQ_GHZ = 28.0
PL0_DB = 61.0               # free space @ 1 m, 28 GHz  (20log10(4pi/c))
BANDWIDTH_MHZ = 100.0
NOISE_DBM = -94.0           # kTB + NF


class Scatterer:
    __slots__ = ("pos", "moved_slot")

    def __init__(self, pos, moved_slot=-10**9):
        self.pos = np.asarray(pos, dtype=float)
        self.moved_slot = moved_slot


class BlockageWave:
    """Moving Gaussian attenuation field: center path + sigma + peak dB."""

    def __init__(self, rng, arena=500.0, speed=8.0, sigma=45.0, peak_db=22.0):
        self.center = np.array([rng.uniform(0, arena), rng.uniform(0, arena), 0.0])
        ang = rng.uniform(0, 2 * np.pi)
        self.vel = np.array([np.cos(ang), np.sin(ang), 0.0]) * speed
        self.sigma = sigma
        self.peak_db = peak_db

    def step(self, dt):
        self.center = self.center + self.vel * dt
        self.center[:2] %= 500.0     # toroidal arena

    def shadow_db(self, p):
        d2 = float(((np.asarray(p)[:2] - self.center[:2]) ** 2).sum())
        return self.peak_db * np.exp(-d2 / (2 * self.sigma ** 2))


class TwinWorld:
    def __init__(self, cfg: dict, rng: np.random.Generator, n: int = 256,
                 arena: float = 500.0, altitude: float = 60.0,
                 n_waves: int = 3, n_scatterers: int = 12,
                 pl_exponent: float = 2.4, scatter_prob: float = 0.04):
        self.rng = rng
        self.n = n
        self.arena = arena
        self.alt = altitude
        self.pl_n = pl_exponent
        self.scatter_prob = scatter_prob
        self.bs = np.array([arena / 2, arena / 2, 1.5])
        self.pos = np.column_stack([
            rng.uniform(0.05 * arena, 0.95 * arena, n),
            rng.uniform(0.05 * arena, 0.95 * arena, n),
            np.full(n, altitude),
        ])
        lanes = rng.integers(0, 4, n) / 4 * 2 * np.pi
        spd = rng.uniform(4.0, 14.0, n)
        self.vel = np.column_stack([np.cos(lanes) * spd, np.sin(lanes) * spd,
                                    np.zeros(n)])
        self.battery = rng.uniform(0.4, 1.0, n)
        self.waves = [BlockageWave(rng, arena) for _ in range(n_waves)]
        self.scatterers = [Scatterer(rng.uniform(
            [0.1 * arena, 0.1 * arena, 0], [0.9 * arena, 0.9 * arena, 30]))
            for _ in range(n_scatterers)]
        self.slot = 0
        self.t = 0.0

    # ---- world evolution -------------------------------------------------
    def step(self, dt: float = 1.0):
        self.slot += 1
        self.t += dt
        for w in self.waves:
            w.step(dt)
        self.pos += self.vel * dt
        # bounce inside arena
        for ax in (0, 1):
            lo, hi = self.pos[:, ax] < 0, self.pos[:, ax] > self.arena
            self.pos[lo, ax] = 0.0
            self.vel[lo, ax] *= -1
            self.pos[hi, ax] = self.arena
            self.vel[hi, ax] *= -1
        # scatterer motion events (drive 'scatterer_moved' truth)
        for s in self.scatterers:
            if self.rng.random() < self.scatter_prob:
                s.pos += self.rng.normal(0, 25.0, 3) * np.array([1, 1, 0.2])
                s.moved_slot = self.slot

    # ---- ground truth ----------------------------------------------------
    def shadow(self, p):
        return sum(w.shadow_db(p) for w in self.waves)

    def truth(self, idx: np.ndarray) -> np.ndarray:
        sh = np.array([self.shadow(self.pos[i]) for i in idx])
        sc = self._scatter_disturbance(idx)
        state = np.array(HYP)[np.zeros(len(idx), dtype=int)]
        state[sh > 10.0] = "blocked"
        fresh = sc > 0.5
        state[fresh & (state != "blocked")] = "scatterer_moved"
        return state

    def _scatter_disturbance(self, idx):
        """max exp(-(slot-age)/3) over scatterers near the slant path."""
        out = np.zeros(len(idx))
        for k, i in enumerate(idx):
            for s in self.scatterers:
                mid = (self.pos[i] + self.bs) / 2
                d = np.linalg.norm(s.pos - mid)
                age = self.slot - s.moved_slot
                if d < 60.0 and age <= 6:
                    out[k] = max(out[k], np.exp(-age / 3.0))
        return out

    def scatter_map(self):
        """Vectorized scatter energy for ALL nodes (arbiter-consistent)."""
        out = np.zeros(self.n)
        mid = (self.pos + self.bs) / 2.0
        for s in self.scatterers:
            age = self.slot - s.moved_slot
            if age > 6:
                continue
            d = np.linalg.norm(mid - s.pos, axis=1)
            e = np.exp(-age / 3.0) * (d < 60.0)
            out = np.maximum(out, e)
        return out

    # ---- modalities ------------------------------------------------------
    def rf_sample(self, i: int, rng: np.random.Generator, k_sub=16):
        d = max(float(np.linalg.norm(self.pos[i] - self.bs)), 1.0)
        sh = self.shadow(self.pos[i])
        pl = PL0_DB + 10 * self.pl_n * np.log10(d) + sh
        tx_dbm = 10.0
        radial = float(np.dot(self.vel[i], (self.bs - self.pos[i]) /
                              (np.linalg.norm(self.bs - self.pos[i]) + 1e-9)))
        dop = FREQ_GHZ * 1e-3 * radial / C_KMS * BANDWIDTH_MHZ  # Hz scale
        if sh > 10.0:
            kfac = 0.5          # Rayleigh-ish (blocked)
        elif self._scatter_disturbance(np.array([i]))[0] > 0.5:
            kfac = 3.0          # weakened LoS
        else:
            kfac = 10.0         # strong LoS
        k_lin = 10 ** (kfac / 10)
        h = np.empty(k_sub, dtype=complex)
        subc = np.linspace(-BANDWIDTH_MHZ / 2, BANDWIDTH_MHZ / 2, k_sub)
        phase_dop = 2 * np.pi * dop * subc * 1e-6
        los = np.sqrt(k_lin / (1 + k_lin)) * np.exp(1j * phase_dop)
        scat = np.sqrt(1 / (1 + k_lin)) * (
            rng.normal(0, 1 / np.sqrt(2), k_sub) + 1j * rng.normal(0, 1 / np.sqrt(2), k_sub))
        h = los + scat
        prx = tx_dbm - pl + 20 * np.log10(np.abs(h) + 1e-9)
        snr = prx - NOISE_DBM
        return np.clip(prx, -140, -40), np.clip(snr, -15, 40), h, pl, sh

    def render_frame(self, i: int, rng: np.random.Generator, size=32):
        """Oblique 32x32 view toward the BS. LoS: bright corridor down the
        middle; blocked: dark ellipse across it; scatterer: side blob."""
        f = np.zeros((size, size), dtype=np.float32)
        f[:, size // 2 - 2:size // 2 + 2] = 0.55           # corridor
        f += rng.normal(0, 0.02, (size, size)).astype(np.float32)  # sensor noise
        d = float(np.linalg.norm(self.pos[i] - self.bs))
        sh = self.shadow(self.pos[i])
        sd = self._scatter_disturbance(np.array([i]))[0]
        if sh > 10.0:
            cy = int(np.clip(size * min(d / self.arena, 0.9), 4, size - 3))
            rr = max(2, int(sh / 6))
            yy, xx = np.mgrid[0:size, 0:size]
            ell = ((yy - cy) ** 2 + 0.5 * (xx - size / 2) ** 2) < rr ** 2
            f[ell] -= 0.5
        if sd > 0.5:
            yy, xx = np.mgrid[0:size, 0:size]
            blob = ((yy - size * 0.35) ** 2 + (xx - size * 0.7) ** 2) < 9
            f[blob] += 0.35 * sd
        f[size - 2:, size // 2 - 1:size // 2 + 1] = 0.8    # own-vehicle marker
        return np.clip(f, 0, 1)[None].astype(np.float32), float(sh)

    def telemetry(self, i: int, rng):
        return dict(pos=self.pos[i].copy(), vel=self.vel[i].copy(),
                    battery=float(self.battery[i]),
                    link_q=float(np.clip(1.0 - self.shadow(self.pos[i]) / 40,
                                         0.05, 1.0)),
                    t_gen=self.t - rng.exponential(0.05))

    # ---- batched observation for the engine --------------------------------
    def observe(self, idx: np.ndarray, rng: np.random.Generator, size=32):
        """frames (B,1,size,size) float32 + shadow (B,) for the given nodes."""
        frames = np.zeros((len(idx), 1, size, size), dtype=np.float32)
        sh = np.zeros(len(idx))
        for k, i in enumerate(idx):
            fr, s = self.render_frame(int(i), rng, size)
            frames[k] = fr
            sh[k] = s
        return frames, sh

    # ---- arbiter forward model -------------------------------------------
    def physics_signature(self, i: int, claim: str):
        """Expected (mean_rsrp, max_shadow, scatter_energy) under the claim."""
        d = max(float(np.linalg.norm(self.pos[i] - self.bs)), 1.0)
        pl = PL0_DB + 10 * self.pl_n * np.log10(d)
        if claim == "los":
            return -10.0 - pl, 0.0, 0.0
        if claim == "blocked":
            return -10.0 - pl - 20.0, 22.0, 0.0
        if claim == "scatterer_moved":
            return -10.0 - pl - 6.0, 6.0, 1.0
        return None
