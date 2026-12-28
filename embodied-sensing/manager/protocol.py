"""Shared protocol core for the learned-manager pipeline: world setup, per-decision
fusion + feature extraction, and the handcrafted (rule) policy that produces oracle
labels for fine-tuning and the baseline handcrafted action at eval time."""
from __future__ import annotations

import numpy as np

from sim.common import load_cfg
from sim.fusion import HYPOTHESES, combine_conjunctive, discount, physics_veto
from sim.trust import TrustLedger
from sim.world import EMWorld

GRID, N_AGENTS, CL, PATCH = 8, 64, 8, 4
ROUNDS = 40
LAT = {"reflex": 0.05, "tier1": 1.0, "tier2": 20.0}


def setup_world(cfg, seed, byz_weight):
    rng = np.random.default_rng(seed)
    world = EMWorld(GRID, N_AGENTS, rng, block_prob=0.35)
    for k in range(N_AGENTS):
        i, j = rng.integers(0, GRID - PATCH + 1, 2)
        world.coverage[k] = [(a, b) for a in range(i, i + PATCH) for b in range(j, j + PATCH)]
    q = rng.uniform(0.4, 1.0, N_AGENTS)
    ledger = TrustLedger(N_AGENTS, {**cfg["trust"], "fingerprint_class_cap": 0.25})
    fp = np.zeros(N_AGENTS, dtype=int); fp[::8] = 1
    byz = np.zeros(N_AGENTS, dtype=bool)
    if byz_weight > 0:
        order = rng.permutation(N_AGENTS)
        acc = 0.0
        for i in order:
            if acc >= byz_weight * q.sum():
                break
            byz[i] = True
            acc += q[i]
    return rng, world, q, ledger, fp, byz


def fuse_cell(cfg, rng, q_v, claims, truth, ledger, voters):
    """Physics-checked fusion for one cell. Returns (fused, pcw, vetoed)."""
    votes = [{"claim": c, "w": float(x)} for c, x in zip(claims, q_v * ledger.r[voters])]
    vetoed = physics_veto(votes, truth, cfg["physics_arbiter"]["p_detect_violation"],
                          cfg["physics_arbiter"]["p_false_accuse"], rng)
    fused = np.zeros(len(HYPOTHESES)); fused[-1] = 1.0
    for i in np.argsort([-v["w"] for v in votes]):
        m = np.zeros(len(HYPOTHESES))
        m[HYPOTHESES.index(votes[i]["claim"])] = 1.0
        fused = combine_conjunctive(fused, discount(m, 0.0 if vetoed[i] else votes[i]["w"]))
    tot = sum(v["w"] for v in votes)
    pcw = sum(v["w"] for i, v in enumerate(votes) if not vetoed[i]) / max(tot, 1e-12)
    return fused, pcw, vetoed


def features_of(cfg, fused, pcw, vetoed, q_v, ledger, voters, aoi_cell):
    top = int(np.argmax(fused[:-1]))
    rest = np.delete(fused[:-1], top)
    runner = float(rest.max()) if len(rest) else 0.0
    w = q_v * ledger.r[voters]
    veto_w = float(sum(w[i] for i in range(len(w)) if vetoed[i]) / max(w.sum(), 1e-12))
    claims_ent = float(-(fused[:-1] * np.log2(fused[:-1] + 1e-12)).sum())
    return {
        "top_mass": round(float(fused[top]), 4),
        "runner_up": round(runner, 4),
        "margin": round(float(fused[top] - runner), 4),
        "physics_consistent_w": round(float(pcw), 4),
        "n_voters": int(len(voters)),
        "mean_rep": round(float(ledger.r[voters].mean()), 4),
        "vetoed_w": round(veto_w, 4),
        "belief_entropy": round(claims_ent, 4),
        "cell_aoi": round(float(aoi_cell), 2),
        "tau": cfg["fusion"]["quorum_tau"],
        "phi": cfg["fusion"]["physics_quorum_phi"],
        "margin_local": cfg["escalation"]["margin_local"],
    }


def rule_action(cfg, feats):
    """Handcrafted oracle policy (the label source).
    - quorums pass, comfortable margin -> accept locally
    - quorums pass, thin margin       -> escalate (twin re-vote)
    - quorums fail, stale cell (>= stale_threshold slots) -> probe (escalate + active probe)
    - quorums fail, fresh cell        -> abstain
    """
    ok = feats["top_mass"] >= cfg["fusion"]["quorum_tau"] and \
         feats["physics_consistent_w"] >= cfg["fusion"]["physics_quorum_phi"]
    if ok:
        return "accept" if feats["margin"] >= cfg["escalation"]["margin_local"] else "escalate"
    return "probe" if feats["cell_aoi"] >= cfg["escalation"].get("stale_threshold_slots", 3.0) else "abstain"


def build_prompt(feats):
    return (
        "You are the cluster coordination manager of an embodied 6G IoT sensing fleet. "
        "Given the fused vote state for one environment hypothesis, choose ONE action: "
        "'accept' (quorums met, comfortable margin — accept locally), 'escalate' (quorums "
        "met but thin margin — send dissenting votes to the cloud twin), 'probe' (quorums "
        "not met and the cell model is stale — escalate and schedule an active probe), or "
        "'abstain' (quorums not met, cell still fresh — keep the previous model value).\n"
        f"State: top mass={feats['top_mass']}, runner-up={feats['runner_up']}, "
        f"margin={feats['margin']}, physics-consistent weight={feats['physics_consistent_w']}, "
        f"vetoed weight fraction={feats['vetoed_w']}, mean voter reputation={feats['mean_rep']}, "
        f"belief entropy={feats['belief_entropy']}, cell staleness={feats['cell_aoi']} slots, "
        f"voters={feats['n_voters']}, mass quorum={feats['tau']}, physics quorum={feats['phi']}, "
        f"local margin threshold={feats['margin_local']}.\n"
        'Respond with JSON only: {"action": "..."}'
    )
