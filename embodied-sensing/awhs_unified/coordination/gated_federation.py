"""Movement + KL-gated line-summary federation (A10). Push a line's summary
only when its centroid moved > threshold OR KL(current || pushed) > eps;
otherwise serve the cached summary. Reports push reduction, staleness,
decision mismatch."""
from __future__ import annotations

import numpy as np


def kl_mass(p, q):
    p = np.clip(np.asarray(p, float), 1e-12, None)
    q = np.clip(np.asarray(q, float), 1e-12, None)
    return float((p * np.log(p / q)).sum())


class GatedFederation:
    def __init__(self, kl_eps: float = 0.02, move_thresh: float = 0.5):
        self.kl_eps, self.move_thresh = kl_eps, move_thresh
        self.cache = {}        # lid -> {"mass": m, "centroid": c, "round": r}
        self.pushes = 0
        self.serves = 0
        self.staleness_rounds = []
        self.mismatches = 0

    def should_push(self, lid, mass4, centroid, rnd):
        cur = np.asarray(mass4[:4], float)
        rec = self.cache.get(lid)
        if rec is None:
            push = True
        else:
            moved = float(np.linalg.norm(np.asarray(centroid) - rec["centroid"]))
            push = moved > self.move_thresh or kl_mass(cur, rec["mass"]) > self.kl_eps
        if push:
            self.cache[lid] = {"mass": cur, "centroid": np.asarray(centroid),
                               "round": rnd}
            self.pushes += 1
        else:
            self.serves += 1
            self.staleness_rounds.append(rnd - rec["round"])
            if int(np.argmax(cur[:3])) != int(np.argmax(rec["mass"][:3])):
                self.mismatches += 1
        return push

    def report(self, total_decisions: int):
        tot = self.pushes + self.serves
        return {"pushes": self.pushes, "serves": self.serves,
                "push_reduction_pct": 100.0 * self.serves / max(tot, 1),
                "staleness_rounds_mean": float(np.mean(self.staleness_rounds))
                if self.staleness_rounds else 0.0,
                "decision_mismatch_pct": 100.0 * self.mismatches
                / max(total_decisions, 1)}
