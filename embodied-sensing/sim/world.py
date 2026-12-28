"""Ground-truth EM world: spatially correlated LoS/blocked grid, agent vantages,
cell dynamics (blockage waves), giving the benchmark a real 'ground-truth EM map'
to score fusion accuracy and world-model staleness against."""
from __future__ import annotations

import numpy as np

STATES = ("los", "blocked")


class EMWorld:
    def __init__(self, grid: int, n_agents: int, rng: np.random.Generator,
                 flip_prob: float = 0.02, block_prob: float = 0.35):
        self.G = grid
        self.rng = rng
        # spatially correlated truth: smoothed random field -> blocked where above threshold
        f = rng.random((grid, grid))
        for _ in range(2):
            f = 0.25 * (np.roll(f, 1, 0) + np.roll(f, -1, 0) +
                        np.roll(f, 1, 1) + np.roll(f, -1, 1))
        self.truth = np.where(f > np.quantile(f, 1 - block_prob), "blocked", "los")
        self.flip_prob = flip_prob
        # vantage: each agent covers a contiguous patch of cells (nearby, correlated view)
        self.coverage = []
        patch = max(2, grid // 4)
        for _ in range(n_agents):
            i = rng.integers(0, grid - patch + 1)
            j = rng.integers(0, grid - patch + 1)
            cells = [(a, b) for a in range(i, i + patch) for b in range(j, j + patch)]
            self.coverage.append(cells)

    def step(self):
        """Blockage waves: small flips, spatially contagious (a flipped cell nudges neighbors)."""
        flips = self.rng.random(self.truth.shape) < self.flip_prob
        for (i, j) in np.argwhere(flips):
            self.truth[i, j] = "blocked" if self.truth[i, j] == "los" else "los"
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < self.G and 0 <= b < self.G and self.rng.random() < 0.3:
                    self.truth[a, b] = self.truth[i, j]

    def agents_covering(self, cell):
        return [k for k, cells in enumerate(self.coverage) if cell in cells]
