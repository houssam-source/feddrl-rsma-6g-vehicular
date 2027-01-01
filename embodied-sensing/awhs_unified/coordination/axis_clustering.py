"""Dynamic axis-line clustering: thin additive wrapper around the Phase-1
greedy farthest-anchor + k-NN PCA-ray + hysteresis implementation in
sim/axis_wave/cluster.py (reused read-only), adding churn accounting, refresh
latency, and singleton fallback for -1 nodes."""
from __future__ import annotations

import time

import numpy as np

from sim.axis_wave.cluster import cluster_axes, hysteresis


class AxisClusterer:
    def __init__(self, lane_width: float = 2.0, c_frames: int = 8,
                 l_max: int = 32):
        self.lane_width, self.c, self.l_max = lane_width, c_frames, l_max
        self.labels = None
        self.geo = None
        self.frame = 0
        self.churn_events = 0
        self.refresh_ms = []
        self.singletons_last = 0

    def __call__(self, world, base_labels):
        """Engine hook: returns node->line labels from LIVE geometry; falls
        back to the static grid labels if clustering degenerates."""
        self.frame += 1
        t0 = time.perf_counter()
        try:
            if self.labels is None or self.frame % self.c == 0:
                new_labels, self.geo = cluster_axes(
                    world.pos[:, :2], self.lane_width, self.l_max)
            else:
                new_labels, self.geo = hysteresis(
                    world.pos[:, :2], self.labels, self.geo, self.lane_width)
            self.churn_events += int(np.sum(new_labels != self.labels)) \
                if self.labels is not None else 0
            self.labels = new_labels
            out = new_labels.copy()
            singles = np.flatnonzero(out < 0)
            self.singletons_last = len(singles)
            out[singles] = 1000 + singles      # singleton pseudo-lines
            self.refresh_ms.append((time.perf_counter() - t0) * 1000)
            return out
        except Exception:
            return base_labels

    @property
    def stats(self):
        return {"refresh_ms_mean": float(np.mean(self.refresh_ms))
                if self.refresh_ms else 0.0,
                "churn_total": int(self.churn_events),
                "singletons_last": int(self.singletons_last)}
