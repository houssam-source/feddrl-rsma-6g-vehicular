"""Block 6: PCA codec — train-only fit, float32/float16/int8 payloads,
incremental + randomized PCA baselines, downstream-impact metrics helpers.

Invariants (tested): W^T W = I (1e-12), test-set statistics CANNOT alter the
fitted projection (fit frozen after finalize()).
"""
from __future__ import annotations

import numpy as np


class PCACodec:
    def __init__(self, k: int | None = None, var_keep: float | None = None):
        assert (k is None) != (var_keep is None), "give either k or var_keep"
        self.k, self.var_keep = k, var_keep
        self.mean_ = None
        self.W_ = None
        self.evr_ = None       # explained variance ratio (fit-time)
        self._finalized = False

    def fit(self, X: np.ndarray):
        assert not self._finalized, "PCA frozen: test data must never refit"
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(0)
        U, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        evr = (S ** 2) / max((S ** 2).sum(), 1e-300)
        k = self.k if self.k else int(np.searchsorted(
            np.cumsum(evr), self.var_keep) + 1)
        k = min(k, len(evr))
        self.W_ = Vt[:k].T                    # (d, k) orthonormal columns
        self.evr_ = evr[:k]
        self.k = k
        return self

    def finalize(self):
        self._finalized = True
        return self

    def encode(self, X):
        return (np.asarray(X, float) - self.mean_) @ self.W_

    def decode(self, Z):
        return np.asarray(Z, float) @ self.W_.T + self.mean_

    # ---- quantized payloads ----------------------------------------------
    @staticmethod
    def quantize(Z, mode="float32"):
        if mode == "float32":
            b = np.asarray(Z, np.float32).tobytes()
        elif mode == "float16":
            b = np.asarray(Z, np.float16).tobytes()
        elif mode == "int8":
            s = np.abs(Z).max(0, keepdims=True) / 127.0 + 1e-12
            q = np.round(Z / s).astype(np.int8)
            b = q.tobytes() + s.astype(np.float16).tobytes()
        else:
            raise ValueError(mode)
        return b

    def bytes_per_update(self, mode="float32"):
        base = self.k * {"float32": 4, "float16": 2, "int8": 1}[mode]
        overhead = self.k * 2 if mode == "int8" else 0
        return base + overhead


def incremental_pca(X_batches, k: int, d: int, seed=0):
    """Standard two-pass 'incremental' PCA (running mean/cov accumulation)
    — honest baseline, not a stochastic online method."""
    mean = np.zeros(d)
    n = 0
    for X in X_batches:
        n += len(X)
        mean += X.sum(0)
    mean /= n
    C = np.zeros((d, d))
    for X in X_batches:
        Xc = X - mean
        C += Xc.T @ Xc
    _, S, Vt = np.linalg.svd(C / max(n - 1, 1))
    return mean, Vt[:k].T


def randomized_pca(X, k: int, q: int = 4, seed=0):
    """Halko et al. sketch. Right singular vectors of the sketch B=Q^T X are
    (approximately) those of X directly -> return them in the ORIGINAL
    feature space; no re-projection through Q (that was a bug: dims lie in
    R^d, not in the sketch basis)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    Omega = rng.standard_normal((X.shape[1], k + q))
    Y = X @ Omega
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ X
    _, _, Vt = np.linalg.svd(B, full_matrices=False)
    return Vt[:k].T
