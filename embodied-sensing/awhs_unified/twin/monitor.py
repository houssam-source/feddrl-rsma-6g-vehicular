"""Structured per-stage profiler: latency (ms), energy (J), messages, bytes,
AoI, safety counters, GPU/CPU snapshot. Energy constants reuse the committed
core config (config.yaml [ASSUMPTION] 6G radio numbers) via load path.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np


class Monitor:
    def __init__(self):
        self.latency = {}     # stage -> list of ms
        self.counters = {}    # name -> float
        self._t0 = None
        self._stage = None

    @contextmanager
    def stage(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.latency.setdefault(name, []).append(
                (time.perf_counter() - t0) * 1000.0)

    def add(self, name, value=1.0):
        self.counters[name] = self.counters.get(name, 0.0) + value

    def stats(self, pct=(50, 95, 99)):
        out = {}
        for k, v in self.latency.items():
            a = np.asarray(v, float)
            out[k] = {"n": len(a), "mean_ms": float(a.mean()),
                      "total_ms": float(a.sum()),
                      **{f"p{p}_ms": float(np.percentile(a, p)) for p in pct}}
        return {"latency": out, "counters": dict(self.counters)}


def gpu_snapshot():
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return {"cuda": True, "vram_used_mib": (total - free) / 2 ** 20,
                    "vram_total_mib": total / 2 ** 20}
    except Exception:
        pass
    return {"cuda": False}
