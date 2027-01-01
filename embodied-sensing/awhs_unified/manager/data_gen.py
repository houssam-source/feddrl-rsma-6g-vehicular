"""Leakage-free decision-dataset exporter: runs unified closed-loop rollouts and
records (REAL per-round features, oracle action) rows. Split by SCENARIO+SEED:
a (seed, scenario, episode) key belongs to exactly one split. Teacher labels:
manager.protocol.rule_action on the actual dead-sink beliefs.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from awhs_unified.manager.protocol import build_prompt, rule_action
from awhs_unified.twin.digital_twin import AB, ClosedLoop

SCENARIOS = [
    dict(name="clean", beta=0.0, geometry="scatter"),
    dict(name="beta02_scatter", beta=0.2, geometry="scatter"),
    dict(name="beta04_scatter", beta=0.4, geometry="scatter"),
    dict(name="beta04_single", beta=0.4, geometry="single_line"),
    dict(name="beta04_multi", beta=0.4, geometry="multi_line"),
    dict(name="beta05_multi", beta=0.5, geometry="multi_line"),
    dict(name="replay_stale", beta=0.3, geometry="scatter",
         strategies=("stale_replay", "byzantine_inversion")),
    dict(name="weak_prior", beta=0.4, geometry="multi_line",
         veto_threshold=0.8),
]
# OOD suite (E6): unseen combinations, never used for labeling-side fitting
OOD_SCENARIOS = [
    dict(name="ood_combo_1", beta=0.45, geometry="multi_line",
         veto_threshold=0.7, dropout_p=0.25,
         strategies=("stale_replay", "byzantine_inversion")),
    dict(name="ood_combo_2", beta=0.5, geometry="single_line",
         veto_threshold=0.8, partition_round=18,
         strategies=("byzantine_inversion", "gps_sybil")),
    dict(name="ood_combo_3", beta=0.35, geometry="multi_line",
         veto_threshold=0.6, dropout_p=0.4,
         strategies=("cross_modal_spoof", "byzantine_inversion")),
]


def _split_of(seed: int, scenario: str, ep: int, fr=(0.7, 0.15, 0.15)):
    h = int(hashlib.sha256(f"{seed}|{scenario}|{ep}".encode()).hexdigest(), 16)
    x = (h % 10_000) / 10_000.0
    return "train" if x < fr[0] else ("val" if x < fr[0] + fr[1] else "test")


def export_dataset(cfg: dict, out_path: str, seeds, episodes_per=6,
                   rounds=25):
    counts, split_ids = {}, {}
    seen = set()
    with open(out_path, "w", encoding="utf-8") as fh:
        for seed in seeds:
            for si, sc in enumerate(SCENARIOS):
                for ep in range(episodes_per):
                    key = (int(seed), sc["name"], int(ep))
                    assert key not in seen, f"duplicate episode {key}"
                    seen.add(key)
                    cl = ClosedLoop(cfg, seed=int(seed) * 100003 + si * 977 + ep,
                                    ab=AB())
                    res = cl.run_episode(rounds=rounds, beta=sc["beta"],
                                         geometry=sc["geometry"],
                                         veto_threshold=sc.get("veto_threshold",
                                                              0.5),
                                         strategies=sc.get("strategies"))
                    sp = _split_of(seed, sc["name"], ep)
                    split_ids.setdefault(sp, set()).add(key)
                    for ri, feats in enumerate(res["feat_rows"]):
                        oracle = rule_action(
                            feats, cfg["fusion"]["quorum_tau"],
                            cfg["fusion"]["physics_quorum_phi"])
                        fh.write(json.dumps({
                            "split": sp, "episode": list(key), "round": ri,
                            "features": feats, "oracle": oracle,
                            "prompt": build_prompt(feats)}) + "\n")
                        counts[sp] = counts.get(sp, 0) + 1
    return {"n_rows": sum(counts.values()), "splits": counts,
            "n_episodes": len(seen),
            "episode_overlap_check": _check_disjoint(split_ids)}


def _check_disjoint(ids: dict):
    ks = [set(v) for v in ids.values()]
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            if ks[i] & ks[j]:
                return f"LEAK between splits {i}/{j}"
    return "OK: splits are episode-disjoint"


def ood_episodes(cfg, seeds, rounds=25):
    """Yield per-episode records for the OOD suite (never exported for
    training; used only in Phase-5 evaluation)."""
    for seed in seeds:
        for si, sc in enumerate(OOD_SCENARIOS):
            cl = ClosedLoop(cfg, seed=int(seed) * 7919 + si * 31 + 12345,
                            ab=AB())
            res = cl.run_episode(
                rounds=rounds, beta=sc["beta"], geometry=sc["geometry"],
                veto_threshold=sc.get("veto_threshold", 0.5),
                dropout_p=sc.get("dropout_p", 0.0),
                partition_round=sc.get("partition_round"),
                strategies=sc.get("strategies"))
            res["scenario"] = sc["name"]
            res["seed"] = int(seed)
            yield res
