"""Experiment 2 — coordination overhead & energy per accepted hypothesis:
flat fleet-wide voting vs. tiered hybrid with vote-margin escalation and cluster caching.
Coordination energy is counted explicitly (quality bar: never quote sensing energy while
hiding vote cost).

Model [ASSUMPTION]: d contested hypotheses per slot. Flat voting runs a fleet-wide vote
round per hypothesis per slot (2N messages each). The hybrid votes once per hypothesis
per cluster and caches the accepted outcome for cache_slots slots (repeat queries are
answered from cache); only vote-margin disagreements escalate to the cloud twin, carrying
the dissenting votes. Reflexes (Tier-0) are free of message cost.
"""
from __future__ import annotations

import json
from pathlib import Path

from sim.common import load_cfg

ROOT = Path(__file__).resolve().parents[2]


def messages_flat(n_agents: int, d_hyp: int) -> int:
    return 2 * n_agents * d_hyp


def messages_hybrid(n_agents: int, cluster_size: int, d_hyp: int,
                    p_dis: float, cache_slots: int) -> float:
    n_clusters = n_agents // cluster_size
    # one intra-cluster vote round per hypothesis per cache lifetime
    vote_rounds = d_hyp / cache_slots
    m1 = 2 * n_agents * vote_rounds
    # escalation: contested hypotheses travel up with dissenting votes attached
    m2 = p_dis * d_hyp * (n_clusters * 0.5 + 1)
    return m1 + m2


def energy_per_hypothesis(cfg, n_msgs: float, n_probes: float) -> float:
    e = cfg["energy"]
    return n_msgs * (e["e_tx_vote_j"] + e["e_rx_j"]) + n_probes * e["e_probe_j"]


def main():
    cfg = load_cfg()
    n = cfg["fleet"]["n_agents"]
    cs = cfg["fleet"]["agents_per_cluster"]
    e = cfg["energy"]
    d_hyp = 8            # [ASSUMPTION] contested hypotheses per slot fleet-wide
    cache_slots = 10     # [ASSUMPTION] cluster cache lifetime for accepted hypotheses
    rows = []
    for p_dis in cfg["escalation"]["p_disagreement"]:
        flat_m = messages_flat(n, d_hyp)
        hyb_m = messages_hybrid(n, cs, d_hyp, p_dis, cache_slots)
        rows.append({
            "p_disagreement": p_dis,
            "flat_msgs": flat_m, "hybrid_msgs": round(hyb_m, 1),
            "flat_energy_uj": energy_per_hypothesis(cfg, flat_m, d_hyp) * 1e6,
            "hybrid_energy_uj": energy_per_hypothesis(cfg, hyb_m, p_dis * d_hyp) * 1e6,
            "hybrid_over_flat_msgs": hyb_m / flat_m,
        })
        print(f"[overhead] p_dis={p_dis}: flat {flat_m} msgs | hybrid {hyb_m:.0f} "
              f"({hyb_m/flat_m:.3f}x)", flush=True)
    # scalability sweep (p_dis = 0.1)
    sweep = []
    for n_agents in [64, 128, 256, 512, 1024, 2048]:
        flat_m = messages_flat(n_agents, d_hyp)
        hyb_m = messages_hybrid(n_agents, cs, d_hyp, 0.1, cache_slots)
        sweep.append({"n_agents": n_agents, "flat_msgs": flat_m, "hybrid_msgs": round(hyb_m, 1)})
    dest = ROOT / "results" / "overhead.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"assumptions": {"d_hyp_per_slot": d_hyp, "cache_slots": cache_slots},
                                "energy_cfg_j": {k: e[k] for k in e},
                                "rows": rows, "scalability": sweep}, indent=2), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main()
