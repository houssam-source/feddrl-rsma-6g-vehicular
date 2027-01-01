"""Composable adversarial suite (provenance tag: 'adversarial_injected').

Attacks operate at WEIGHT fraction beta (matching the core sim semantics:
beta = fraction of fleet weight under attacker control) and GEOMETRY:
  scatter      -> compromised nodes spread uniformly across lines
  single_line  -> all attacker weight concentrated in one axis line
  multi_line   -> attacker weight spread over ceil(beta*L) whole lines
Strategies (composable):
  byzantine_inversion    classic los<->blocked claim flip (handled downstream
                         at claim generation; flagged here)
  cross_modal_spoof      RF stats forged toward the opposite hypothesis while
                         the visual feed still shows truth (and vice versa)
  stale_replay           re-broadcast old valid frames/RF with forged fresh
                         timestamps (AoI + motion-consistency must catch it)
  gps_sybil              extra fake nodes claiming distinct positions on a
                         line (cluster anomaly must catch it)
  channel_faults         random drops / burst outages / partitions / churn
"""
from __future__ import annotations

import numpy as np


class AttackSuite:
    def __init__(self, beta: float, geometry: str = "scatter",
                 strategies: tuple = ("byzantine_inversion",),
                 sybil_extra: int = 0, drop_p: float = 0.0,
                 burst_p: float = 0.0, partition: bool = False):
        assert geometry in ("scatter", "single_line", "multi_line")
        self.beta = float(beta)
        self.geometry = geometry
        self.strategies = set(strategies)
        self.sybil_extra = int(sybil_extra)
        self.drop_p = float(drop_p)
        self.burst_p = float(burst_p)
        self.partition = bool(partition)

    # ---- node selection by geometry -------------------------------------
    def select_compromised(self, rng, n: int, labels: np.ndarray) -> np.ndarray:
        k = int(round(self.beta * n))
        if k <= 0:
            return np.zeros(0, dtype=int)
        if self.geometry == "scatter":
            return rng.choice(n, size=k, replace=False)
        lines = np.unique(labels[labels >= 0])
        if self.geometry == "single_line":
            target = lines[rng.integers(len(lines))] if len(lines) else -1
            pool = np.flatnonzero(labels == target) if target >= 0 else \
                rng.choice(n, size=k, replace=False)
            return pool[: k] if len(pool) >= k else pool
        # multi_line: ceil(beta*L) whole lines
        need = max(1, int(np.ceil(self.beta * max(len(lines), 1))))
        chosen = rng.choice(lines, size=min(need, len(lines)), replace=False) \
            if len(lines) else np.array([], dtype=int)
        pool = np.concatenate([np.flatnonzero(labels == c) for c in chosen]) \
            if len(chosen) else np.array([], dtype=int)
        return pool[:k] if len(pool) >= k else pool

    # ---- observation-level corruptions -----------------------------------
    def corrupt_observations(self, obs: dict, world, compromised: np.ndarray,
                             rng) -> dict:
        """Mutates obs in place and returns sybil additions.
        obs: node -> MultiModalObservation (with .rf/.visual/.tel set)."""
        added = {}
        by = self.strategies
        for i in compromised:
            o = obs.get(int(i))
            if o is None:
                continue
            o.compromised = True
            o.strategy = "+".join(sorted(by)) or "byzantine_inversion"
            if "cross_modal_spoof" in by and o.rf is not None:
                # forge RF stats toward the OPPOSITE hypothesis of truth
                o.rf = o.rf.__class__(
                    rsrp_dbm=o.rf.rsrp_dbm + rng.normal(12.0, 1.0, o.rf.rsrp_dbm.shape),
                    snr_db=o.rf.snr_db + 12.0, t_gen=o.rf.t_gen, h_est=None)
            if "stale_replay" in by:
                # replay a valid-looking old frame with forged fresh timestamp
                if o.visual is not None:
                    lag = rng.uniform(3.0, 8.0)
                    o.visual = o.visual.__class__(
                        frame=o.visual.frame, t_gen=o.visual.t_gen - lag)
                    o.tel = o.tel.__class__(
                        pos=o.tel.pos, vel=o.tel.vel, battery=o.tel.battery,
                        link_q=o.tel.link_q,
                        t_gen=o.tel.t_gen + lag)      # forged fresh clock
        if "gps_sybil" in by and self.sybil_extra and world is not None:
            base_nodes = list(obs)
            for j in range(self.sybil_extra):
                src = int(rng.choice(base_nodes))
                fake = max(base_nodes) + 1000 + j
                o = obs[src]
                pos = o.tel.pos + rng.normal(0, 8.0, 3) if o.tel else \
                    world.pos[src] + rng.normal(0, 8.0, 3)
                from awhs_unified.inputs.base import Telemetry, VisualFeed, \
                    MultiModalObservation
                fake_o = MultiModalObservation(
                    node=fake, slot=o.slot,
                    visual=o.visual,
                    rf=o.rf,
                    tel=Telemetry(pos=pos, vel=o.tel.vel.copy(),
                                  battery=o.tel.battery, link_q=o.tel.link_q,
                                  t_gen=o.tel.t_gen, gps_ok=False),
                    t_rx=o.t_rx, provenance="adversarial_injected",
                    truth=None, compromised=True, strategy="gps_sybil")
                added[fake] = fake_o
        return added

    # ---- network fault injection ------------------------------------------
    def apply_channel_faults(self, obs: dict, rng) -> dict:
        """drops / bursts / partition: mutates by removing observations."""
        nodes = list(obs)
        if self.drop_p > 0:
            for i in nodes:
                if rng.random() < self.drop_p:
                    obs.pop(i, None)
        if self.burst_p > 0 and rng.random() < self.burst_p and nodes:
            cut = rng.choice(nodes, size=min(len(nodes), max(1, len(nodes) // 5)),
                             replace=False)
            for i in cut:
                obs.pop(int(i), None)
        if self.partition and nodes:
            half = len(nodes) // 2
            for i in nodes[half:]:
                obs.pop(i, None)
        return obs
