"""Calibration: temperature scaling (val-split only), isotonic regression,
ECE / Brier audit — pure numpy (sklearn unavailable offline)."""
from __future__ import annotations

import numpy as np


def temperature_scale(logits: np.ndarray, labels: np.ndarray,
                      lo=0.05, hi=10.0, iters=32) -> float:
    """Golden-section search on NLL, VAL split only. Returns T >= 1 clamp is
    NOT applied (underconfident nets may want T<1); bounded search instead."""
    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels, dtype=int)

    def nll(T):
        z = logits / T
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        return -np.log(p[np.arange(len(labels)), labels] + 1e-12).mean()

    phi = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = nll(c), nll(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = nll(d)
    return float((a + b) / 2)


def apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    z = np.asarray(logits, float) / max(T, 1e-6)
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    p = np.asarray(probs, float)
    conf = p.max(1)
    pred = p.argmax(1)
    acc = (pred == np.asarray(labels, int)).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total, err = 0.0, 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            total += m.sum()
            err += m.sum() * abs(acc[m].mean() - conf[m].mean())
    return float(err / max(total, 1))


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.asarray(probs, float)
    y = np.zeros_like(p)
    y[np.arange(len(p)), np.asarray(labels, int)] = 1.0
    return float(((p - y) ** 2).sum(1).mean())


def isotonic(scores: np.ndarray, labels: np.ndarray):
    """Pool-adjacent-violators; returns (fitted breakpoints) for mapping
    score -> probability. Used as an alternative calibrator."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, float)
    order = np.argsort(s)
    ys = y[order]
    # PAV
    vals = list(ys)
    wts = [1.0] * len(vals)
    i = 0
    while i < len(vals) - 1:
        if vals[i] > vals[i + 1] + 1e-12:
            w = wts[i] + wts[i + 1]
            v = (vals[i] * wts[i] + vals[i + 1] * wts[i + 1]) / w
            vals[i:i + 2] = [v]
            wts[i:i + 2] = [w]
            i = max(i - 1, 0)
        else:
            i += 1
    # expand back
    out = np.empty(len(ys))
    k = 0
    for v, w in zip(vals, wts):
        n = int(round(w))
        out[k:k + n] = v
        k += n
    return s[order], out[order]
