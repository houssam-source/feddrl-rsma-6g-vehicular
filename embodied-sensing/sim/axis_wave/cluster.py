"""Dynamic axis-line clustering from drone geometry (AWHS, brief Sec. 2.1).

Vectorized greedy sweep per spec: farthest-from-last-centroid anchor -> k-NN
neighborhood -> 2x2 PCA ray -> absorb unassigned nodes within eps_perp of the
ray; stop at L_max. Hysteresis between full refreshes (every C frames): keep
labels unless perpendicular distance exceeds 2*eps_perp (then label -1).

NOTE (Deviations): the repo has no mobility step; positions are supplied by
axis_wave.wave.step_positions. No sim/robustness.py exists; patterns are taken
from sim/experiments/run_robustness.py.
"""
from __future__ import annotations

import numpy as np

L_MAX = 32
K_NN = 12
C_FRAMES = 8


def _principal_dir(pts: np.ndarray) -> np.ndarray:
    x = pts - pts.mean(0)
    cov = x.T @ x / max(len(x) - 1, 1)
    a, b, c = cov[0, 0], cov[0, 1], cov[1, 1]
    th = 0.5 * np.arctan2(2.0 * b, a - c)
    return np.array([np.cos(th), np.sin(th)])


def cluster_axes(pos: np.ndarray, lane_width: float, l_max: int = L_MAX,
                 k: int = K_NN) -> tuple[np.ndarray, dict]:
    """Full greedy re-cluster. Returns labels (N,) with -1 for unassigned, and
    per-line {'centroid','dir','members'} geometry."""
    n = len(pos)
    eps = 2.0 * lane_width
    labels = np.full(n, -1, dtype=int)
    assigned = np.zeros(n, dtype=bool)
    geo = {}
    last = pos.mean(0)
    for lid in range(l_max):
        rem = ~assigned
        if not rem.any():
            break
        rem_idx = np.flatnonzero(rem)
        d_last = ((pos[rem_idx] - last) ** 2).sum(1)
        anchor = rem_idx[int(np.argmax(d_last))]
        d = ((pos - pos[anchor]) ** 2).sum(1)
        nb = np.argpartition(d, k + 1)[: k + 1]
        u = _principal_dir(pos[nb])
        rel = pos - pos[anchor]
        t = rel @ u
        perp = np.linalg.norm(rel - np.outer(t, u), axis=1)
        hit = (~assigned) & (perp <= eps) & (t >= -lane_width)
        if hit.sum() < 2:                      # degenerate line: skip, keep sweeping
            assigned[anchor] = True            # anchor consumed as singleton candidate
            continue
        labels[hit] = lid
        assigned |= hit
        geo[lid] = {"centroid": pos[hit].mean(0), "dir": u,
                    "members": np.flatnonzero(hit)}
        last = geo[lid]["centroid"]
    return labels, geo


def hysteresis(pos: np.ndarray, labels: np.ndarray, geo: dict,
               lane_width: float) -> tuple[np.ndarray, dict]:
    """Between refreshes: keep labels; demote nodes whose perpendicular distance
    to their line exceeds 2*eps_perp to -1. Lines left with <2 members dissolve."""
    eps = 2.0 * lane_width
    out = labels.copy()
    for lid, g in geo.items():
        rel = pos[g["members"]] - g["centroid"]
        t = rel @ g["dir"]
        perp = np.linalg.norm(rel - np.outer(t, g["dir"]), axis=1)
        bad = g["members"][perp > eps]
        out[bad] = -1
    keep = {}
    for lid, g in geo.items():
        m = np.flatnonzero(out == lid)
        if len(m) >= 2:
            keep[lid] = {"centroid": pos[m].mean(0), "dir": g["dir"], "members": m}
    return out, keep


def cluster_step(pos: np.ndarray, labels: np.ndarray | None, geo: dict | None,
                 frame: int, lane_width: float, c_frames: int = C_FRAMES):
    """C=8: full re-cluster on refresh frames, hysteresis otherwise."""
    if labels is None or frame % c_frames == 0:
        return cluster_axes(pos, lane_width)
    return hysteresis(pos, labels, geo, lane_width)


def benchmark_speed(n=256, lane_width=2.0, trials=200):
    rng = np.random.Generator(0)
    import time
    t0 = time.perf_counter()
    for _ in range(trials):
        cluster_axes(rng.uniform(0, 100, (n, 2)), lane_width)
    dt = time.perf_counter() - t0
    return trials / dt
