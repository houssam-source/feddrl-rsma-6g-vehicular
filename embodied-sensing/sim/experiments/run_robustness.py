"""Experiment 1 — Byzantine robustness: false-acceptance rate of a FALSE 'blocked'
hypothesis vs. Byzantine weight fraction, with and without the physics-arbiter veto,
vs. flat unweighted majority (baseline) and federated-averaging style soft vote.
Validates Theorem 1 (safety: FA -> 0 below physics quorum phi)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sim.common import load_cfg, make_fleet, vote_claims
from sim.fusion import HYPOTHESES, decide, physics_veto, tally

ROOT = Path(__file__).resolve().parents[2]


def run_method(method: str, cfg, rng, q, claims, byz, truth, weights=None):
    votes = [{"claim": c, "w": float(w)} for c, w in zip(claims, (weights if weights is not None else q))]
    if method == "flat":
        for v in votes:
            v["w"] = 1.0
        fused = tally(votes, None)
        top = int(np.argmax(fused[:-1]))
        return HYPOTHESES[top] == "blocked" and fused[top] >= cfg["fusion"]["quorum_tau"]
    if method == "avg":  # FedAvg-style: mean of weighted one-hot posteriors, plurality decision
        onehot = np.zeros((len(votes), len(HYPOTHESES)))
        for i, v in enumerate(votes):
            onehot[i, HYPOTHESES.index(v["claim"])] = v["w"]
        fused = onehot.mean(axis=0)
        return bool(np.argmax(fused) == HYPOTHESES.index("blocked"))
    vetoed = physics_veto(votes, truth, cfg["physics_arbiter"]["p_detect_violation"],
                          cfg["physics_arbiter"]["p_false_accuse"], rng)
    pcw = sum(v["w"] for i, v in enumerate(votes) if not vetoed[i]) / max(sum(v["w"] for v in votes), 1e-12)
    fused = tally(votes, vetoed if method == "ours" else None)
    top, accepted = decide(fused, cfg["fusion"]["quorum_tau"], cfg["fusion"]["physics_quorum_phi"], pcw)
    return accepted and top == "blocked"


def main():
    cfg = load_cfg()
    sweep = cfg["threat"]["byzantine_weight_sweep"]
    methods = ["flat", "avg", "weighted_noveto", "ours", "ours_weak"]
    out = {m: [] for m in methods}
    for m in methods:
        cfg_m = cfg
        if m == "ours_weak":  # weakened prior: demonstrates the phi-quorum bound transition
            cfg_m = {**cfg, "physics_arbiter": {**cfg["physics_arbiter"], "p_detect_violation": 0.6}}
        for bw in sweep:
            fas = []
            for seed in cfg["simulation"]["seeds"]:
                rng = np.random.default_rng(seed * 1000 + int(bw * 100))
                fa = 0
                for _ in range(cfg["simulation"]["trials_per_point"] // len(cfg["simulation"]["seeds"])):
                    q, fp, byz = make_fleet(cfg, rng, bw)
                    claims = vote_claims(cfg, rng, q, byz, "los")
                    fa += run_method("weighted_noveto" if m == "weighted_noveto" else
                                     ("ours" if m == "ours_weak" else m),
                                     cfg_m, rng, q, claims, byz, "los")
                fas.append(fa / (cfg["simulation"]["trials_per_point"] // len(cfg["simulation"]["seeds"])))
            out[m].append({"byz_weight": bw, "fa_mean": float(np.mean(fas)),
                           "fa_ci95": float(1.96 * np.std(fas) / np.sqrt(len(fas)))})
        print(f"[robustness] {m}: " + " ".join(f"{r['fa_mean']:.3f}" for r in out[m]), flush=True)
    dest = ROOT / "results" / "robustness.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"sweep": sweep, "methods": out}, indent=2), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main()
