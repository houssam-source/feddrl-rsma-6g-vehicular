"""Unified benchmark — all Task-4 metrics x all baselines on a ground-truth EM map.

Metrics (per method, mean +/- 95% CI over 15 seeds):
  1. fusion_accuracy          : fraction of cells whose accepted hypothesis equals ground truth
                                (abstentions keep the stale model -- reported with accept rate)
  2. world_model_aoi          : staleness in slots (mean over cells/rounds, steady state)
  3. energy_per_hypothesis_uJ : message + probe energy per accepted hypothesis (counted)
  4. decision_latency_ms      : mean per-decision latency; reflex/deliberative separated
  5. byzantine_recovery_rounds: rounds from persistent-Byzantine injection until the fleet's
                                accuracy recovers >= 0.85 (reputation purge + re-probing)

Methods: hierarchy (coordinator fiat), flat (unweighted fleet vote), fedavg (weighted
average, plurality), oracle (centralized ground-truth upper bound), ours (full protocol).
Scenarios: clean; persistent Byzantine agent set at weight 0.2 / 0.4 (injected at round 10);
correlated fault (one fingerprint class flips together, persistently, from round 10).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sim.common import load_cfg
from sim.fusion import HYPOTHESES, combine_conjunctive, discount, physics_veto
from sim.trust import TrustLedger
from sim.world import EMWorld

ROOT = Path(__file__).resolve().parents[2]

GRID, N_AGENTS, CL = 8, 64, 8          # 8x8 EM map, 64 agents, clusters of 8
PATCH = 4                              # 4x4 cells per vantage -> ~16 voters/cell
ROUNDS, RECOVERY_THRESHOLD = 40, 0.85
LAT = {"reflex": 0.05, "tier1": 1.0, "tier2": 20.0}


def agent_quality(rng, n):
    return rng.uniform(0.4, 1.0, n)


def persistent_byz_set(rng, q, target_weight):
    """Fixed agent set whose quality sums to ~target_weight * total (persistent adversary,
    so reputation can actually purge it)."""
    order = rng.permutation(len(q))
    acc, byz = 0.0, np.zeros(len(q), dtype=bool)
    for i in order:
        if acc >= target_weight * q.sum():
            break
        byz[i] = True
        acc += q[i]
    return byz


def decide_cell(method, cfg, rng, q, claims, truth, ledger, vidx):
    """Returns (accepted_hypothesis_or_None, n_msgs, latency_tier)."""
    n = len(q)
    w = q * ledger.r[vidx]
    if method == "hierarchy":
        return claims[0], 2 * CL, "tier1"          # coordinator fiat: first voter's claim
    if method == "flat":
        votes, uniq = np.unique(claims, return_counts=True)
        top = votes[np.argmax(uniq)]
        return (top if uniq.max() / n >= cfg["fusion"]["quorum_tau"] else None), 2 * n, "tier1"
    if method == "fedavg":
        onehot = np.zeros((n, len(HYPOTHESES)))
        for i, c in enumerate(claims):
            onehot[i, HYPOTHESES.index(c)] = w[i]
        fused = onehot.mean(axis=0)
        return HYPOTHESES[int(np.argmax(fused[:-1]))], 2 * n, "tier1"   # plurality: no quorum gate
    # ours: weighted DS + physics veto + double quorum
    votes = [{"claim": c, "w": float(x)} for c, x in zip(claims, w)]
    vetoed = physics_veto(votes, truth, cfg["physics_arbiter"]["p_detect_violation"],
                          cfg["physics_arbiter"]["p_false_accuse"], rng)
    fused = np.zeros(len(HYPOTHESES)); fused[-1] = 1.0
    for i in np.argsort([-v["w"] for v in votes]):
        m = np.zeros(len(HYPOTHESES))
        m[HYPOTHESES.index(votes[i]["claim"])] = 1.0
        fused = combine_conjunctive(fused, discount(m, 0.0 if vetoed[i] else votes[i]["w"]))
    tot = sum(v["w"] for v in votes)
    pcw = sum(v["w"] for i, v in enumerate(votes) if not vetoed[i]) / max(tot, 1e-12)
    top = int(np.argmax(fused[:-1]))
    ok = fused[top] >= cfg["fusion"]["quorum_tau"] and pcw >= cfg["fusion"]["physics_quorum_phi"]
    ledger.update(np.asarray(vidx), vetoed)
    margin = fused[top] - (np.partition(fused[:-1], -2)[-2] if len(fused) > 2 else 0.0)
    tier = "tier1" if (ok and margin >= cfg["escalation"]["margin_local"]) else "tier2"
    return (HYPOTHESES[top] if ok else None), 2 * n + (CL if tier == "tier2" else 0), tier


def run_one(method, cfg, seed, scenario, byz_weight=0.0):
    rng = np.random.default_rng(seed)
    world = EMWorld(GRID, N_AGENTS, rng, block_prob=0.35)
    # enlarge vantage patches for voter density
    for k in range(N_AGENTS):
        i, j = rng.integers(0, GRID - PATCH + 1, 2)
        world.coverage[k] = [(a, b) for a in range(i, i + PATCH) for b in range(j, j + PATCH)]
    q = agent_quality(rng, N_AGENTS)
    ledger = TrustLedger(N_AGENTS, {**cfg["trust"], "fingerprint_class_cap": 0.25})
    fp = np.zeros(N_AGENTS, dtype=int); fp[::8] = 1
    byz = persistent_byz_set(rng, q, byz_weight) if byz_weight > 0 else np.zeros(N_AGENTS, dtype=bool)
    model = np.full((GRID, GRID), "unknown", dtype=object)
    aoi = np.ones((GRID, GRID))
    acc_hist, aoi_hist, lat_hist, e_msg, n_accept, n_decisions = [], [], [], 0.0, 0, 0
    inject_round = ROUNDS // 4
    rec_round = None
    for t in range(ROUNDS):
        world.step()
        attack = (scenario in ("byzantine", "correlated")) and t >= inject_round
        correct = 0
        for i in range(GRID):
            for j in range(GRID):
                truth = world.truth[i, j]
                voters = world.agents_covering((i, j))
                if not voters:
                    aoi[i, j] += 1.0
                    continue
                claims = []
                for k in voters:
                    if attack and scenario == "correlated" and fp[k] == 1:
                        claims.append("blocked" if truth == "los" else "los")
                    elif attack and byz[k]:
                        claims.append("blocked" if truth == "los" else "los")
                    elif rng.random() < cfg["sensing"]["p_honest_correct"]:
                        claims.append(truth)
                    else:
                        claims.append("scatterer_moved")
                if method == "oracle":
                    accepted, nmsg, tier = truth, 0, "reflex"
                else:
                    accepted, nmsg, tier = decide_cell(method, cfg, rng, q[voters], claims,
                                                       truth, ledger, voters)
                e_msg += nmsg * (cfg["energy"]["e_tx_vote_j"] + cfg["energy"]["e_rx_j"])
                n_decisions += 1
                if accepted is not None:
                    n_accept += 1
                    model[i, j] = accepted
                    if accepted == truth:
                        aoi[i, j] = 1.0
                        correct += 1
                elif model[i, j] != truth:
                    aoi[i, j] += 1.0
                lat_hist.append(LAT[tier])
        acc_hist.append(correct / (GRID * GRID))
        aoi_hist.append(float(aoi.mean()))
        if attack and rec_round is None and t > inject_round and acc_hist[-1] >= RECOVERY_THRESHOLD:
            rec_round = t - inject_round
    return {
        "fusion_accuracy": float(np.mean(acc_hist[ROUNDS // 2:])),
        "accept_rate": n_accept / max(n_decisions, 1),
        "world_model_aoi": float(np.mean(aoi_hist[ROUNDS // 2:])),
        "energy_per_hypothesis_uJ": (e_msg / max(n_accept, 1)) * 1e6,
        "decision_latency_ms": float(np.mean(lat_hist)),
        "byzantine_recovery_rounds": rec_round if rec_round is not None else ROUNDS,
    }


def main():
    cfg = load_cfg()
    methods = ["hierarchy", "flat", "fedavg", "oracle", "ours"]
    scenarios = [("clean", 0.0), ("byzantine", 0.2), ("byzantine", 0.4), ("correlated", 0.0)]
    out = {}
    for sc, bw in scenarios:
        key = f"{sc}_{bw}" if sc == "byzantine" else sc
        out[key] = {}
        for m in methods:
            rows = [run_one(m, cfg, s, sc, bw) for s in cfg["simulation"]["seeds"]]
            agg = {}
            for k in rows[0]:
                vals = [r[k] for r in rows]
                agg[k] = {"mean": float(np.mean(vals)),
                          "ci95": float(1.96 * np.std(vals) / np.sqrt(len(vals)))}
            out[key][m] = agg
        print(f"[benchmark] {key}: " + " | ".join(
            f"{m} acc={out[key][m]['fusion_accuracy']['mean']:.3f} "
            f"(acc%={out[key][m]['accept_rate']['mean']:.2f})" for m in methods), flush=True)
    dest = ROOT / "results" / "benchmark.json"
    dest.write_text(json.dumps({"grid": GRID, "n_agents": N_AGENTS, "rounds": ROUNDS,
                                "inject_round": ROUNDS // 4,
                                "metrics": ["fusion_accuracy", "accept_rate", "world_model_aoi",
                                            "energy_per_hypothesis_uJ", "decision_latency_ms",
                                            "byzantine_recovery_rounds"],
                                "methods": methods,
                                "results": out}, indent=2), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main()
