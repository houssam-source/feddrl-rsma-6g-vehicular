"""Small regression head predicting per-tier counterfactual utility from context features.

Trained on oracle-labeled traces (features, per-tier utilities) — e.g. the campaign's
manager_dataset.jsonl or traces collected during an initial warm-up episode.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class UtilityPredictor:
    def __init__(self, in_dim: int = 3, hidden: int = 32):
        import torch
        self._torch = torch
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, 3),
        )
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.in_dim = in_dim

    def featurize(self, features: dict) -> np.ndarray:
        return np.array([features["aoi"], features["aoi_slope"], features["belief_err"]], dtype=np.float32)

    def fit(self, rows: list, epochs: int = 200):
        torch = self._torch
        X = np.stack([self.featurize(r["features"]) for r in rows])
        # one head per tier via target augmentation: predict utility given (features, tier one-hot)
        Y = np.array([[r["utilities"][t] for t in ("greedy", "beam", "full")] for r in rows], dtype=np.float32)
        Xt = torch.tensor(X)
        Yt = torch.tensor(Y)
        for _ in range(epochs):
            self.opt.zero_grad()
            pred = self.net(Xt)
            loss = ((pred - Yt) ** 2).mean()
            loss.backward()
            self.opt.step()
        return float(loss.item())

    def predict(self, features: dict, tier: str) -> float:
        t_idx = {"greedy": 0, "beam": 1, "full": 2}[tier]
        with self._torch.no_grad():
            pred = self.net(self._torch.tensor(self.featurize(features)).unsqueeze(0))
        return float(pred[0, t_idx])


def load_rows(path: str | Path) -> list:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
