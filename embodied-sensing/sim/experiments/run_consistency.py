"""Experiment 3 — consistency: fused fleet belief converges to ground truth over rounds,
and AoI of the world model under escalation-driven probing. Supports Theorem 4."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sim.common import load_cfg, make_fleet, vote_claims
from sim.fusion import HYPOTHESES, physics_veto, tally
from sim.trust import TrustLedger

ROOT = Path(__file__).resolve().parents[2]


def main():
    cfg = load_cfg()
    rounds = 40
    errors = np.zeros((len(cfg["simulation"]["seeds"]), rounds))
    aoi = np.zeros((len(cfg["simulation"]["seeds"]), rounds))
    for si, seed in enumerate(cfg["simulation"]["seeds"]):
        rng = np.random.default_rng(seed)
        q, fp, byz = make_fleet(cfg, rng, byz_weight=0.15)
        ledger = TrustLedger(len(q), {**cfg["trust"], "fingerprint_class_cap": 0.25})
        truth = "los"
        for t in range(rounds):
            claims = vote_claims(cfg, rng, q, byz, truth)
            votes = [{"claim": c, "w": float(w)} for c, w in zip(claims, ledger.weight(q, np.zeros(len(q)), 1))]
            vetoed = physics_veto(votes, truth, cfg["physics_arbiter"]["p_detect_violation"],
                                  cfg["physics_arbiter"]["p_false_accuse"], rng)
            ledger.update(np.arange(len(q)), vetoed)
            fused = tally(votes, vetoed)
            errors[si, t] = 1.0 - fused[HYPOTHESES.index(truth)]
            # world-model staleness: slots since last accepted non-unknown update
            accepted = fused[HYPOTHESES.index(truth)] >= cfg["fusion"]["quorum_tau"]
            aoi[si, t] = 1.0 if accepted else (aoi[si, t - 1] + 1.0 if t else 1.0)
    dest = ROOT / "results" / "consistency.json"
    dest.write_text(json.dumps({
        "rounds": rounds,
        "belief_error_l2_mean": list(np.sqrt((errors ** 2).mean(axis=0))),
        "belief_error_final_mean": float(errors[:, -1].mean()),
        "aoi_mean_over_rounds": float(aoi[:, rounds // 2:].mean()),
    }, indent=2), encoding="utf-8")
    print(f"[consistency] final belief error {errors[:, -1].mean():.4f} | "
          f"mean AoI (steady) {aoi[:, rounds//2:].mean():.2f} slots")
    print("wrote", dest)


if __name__ == "__main__":
    main()
