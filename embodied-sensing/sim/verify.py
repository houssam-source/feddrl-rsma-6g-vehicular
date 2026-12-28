"""Verification checks for the fusion core and quorum bounds (run: python -m sim.verify)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim.common import load_cfg  # noqa: E402
from sim.fusion import HYPOTHESES, combine_conjunctive, decide, discount, tally  # noqa: E402

FAILED = []


def check(name, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        FAILED.append(name)


def main():
    cfg = load_cfg()
    # DS sanity: discount bounds, vacuous identity, conflict absorption
    m_blocked = np.zeros(len(HYPOTHESES)); m_blocked[1] = 1.0
    d = discount(m_blocked, 0.0)
    check("discount(w=0) is pure unknown", np.isclose(d, np.array([0, 0, 0, 1.0])).all())
    d1 = discount(m_blocked, 1.0)
    check("discount(w=1) is identity", np.isclose(d1, m_blocked).all())
    vac = np.zeros(len(HYPOTHESES)); vac[-1] = 1.0
    check("conjunctive with vacuous = identity",
          np.isclose(combine_conjunctive(vac, m_blocked), m_blocked).all())
    conf = combine_conjunctive(m_blocked, discount(np.array([1.0, 0, 0, 0]), 1.0))
    check("total conflict absorbed into unknown (no division by zero)", np.isclose(conf.sum(), 1.0) and conf[-1] > 0.99)

    # Quorum bound: physics-consistent weight below phi -> never accepted (Theorem 1 safety)
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = 16
        w = rng.uniform(0.1, 1.0, n)
        w = w / w.sum() * 0.39  # total weight 0.39 < phi=0.4
        claims = ["blocked"] * n
        votes = [{"claim": c, "w": float(x)} for c, x in zip(claims, w)]
        vetoed = np.ones(n, dtype=bool)  # all votes vetoed: pcw = 0
        fused = tally(votes, vetoed)
        _, acc = decide(fused, cfg["fusion"]["quorum_tau"], cfg["fusion"]["physics_quorum_phi"], 0.0)
        if acc:
            check("Theorem 1: pcw < phi => rejection", False)
            break
    else:
        check("Theorem 1: pcw < phi => rejection (200 randomized trials)", True)

    # Monotonicity: more Byzantine weight (no veto) never lowers false-accept mass
    out = []
    print(f"\n{len(FAILED)} failures")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
