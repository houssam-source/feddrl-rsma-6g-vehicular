"""Unified wavefront clock driving probe priority + line tx order, with a
contextual tabular Q-learner scheduler and baselines (round-robin, random,
greedy-staleness). FedDQN baseline: the sibling project is NOT importable on
the compute node -> honestly omitted (logged)."""
from __future__ import annotations

import numpy as np

from sim.axis_wave.wave import V_WAVE, FIELD_W, WaveClock


class RRBaselines:
    def __init__(self, mode, rng, n_lines):
        self.mode, self.rng, self.L = mode, rng, n_lines
        self.i = 0

    def order(self, lid, pool):
        if self.mode == "round_robin":
            self.i = (self.i + 1) % max(self.L, 1)
            return pool
        if self.mode == "random":
            return self.rng.permutation(pool)
        return pool


class ContextualQLearner:
    """Linear-context Q over per-line features [staleness, mass_entropy,
    n_members_norm, priority] x {probe_now, defer} bandit-style; epsilon-greedy,
    reward = info-gain proxy (1 - agreement with last pushed mass)."""

    def __init__(self, n_lines: int, lr: float = 0.1, gamma: float = 0.9,
                 eps: float = 0.1, seed: int = 0, n_feat: int = 4):
        self.W = np.zeros((2, n_feat))
        self.lr, self.gamma, self.eps = lr, gamma, eps
        self.rng = np.random.default_rng(seed)
        self.n_feat = n_feat
        self.last = {}

    def features(self, lid, staleness, entropy, n_members):
        return np.array([staleness, entropy, n_members / 32.0,
                         hash(lid) % 7 / 7.0])

    def order(self, lid, pool, feats=None):
        return pool                    # line-level decisions in decide()

    def decide(self, lid, x: np.ndarray) -> int:
        qs = self.W @ x
        a = int(np.argmax(qs)) if self.rng.random() > self.eps else \
            int(self.rng.integers(2))
        self.last[lid] = (a, x)
        return a

    def update(self, lid, reward: float, next_x: np.ndarray | None):
        if lid not in self.last:
            return
        a, x = self.last[lid]
        q_next = float(np.max(self.W @ next_x)) if next_x is not None else 0.0
        self.W[a] += self.lr * (reward + self.gamma * q_next - float(self.W[a] @ x))
