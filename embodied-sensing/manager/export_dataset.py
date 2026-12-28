"""Generate the manager dataset: roll the handcrafted protocol over mixed scenarios,
log (features, rule action) for every cell decision. Output: results/manager_dataset.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manager.protocol import (GRID, N_AGENTS, ROUNDS, build_prompt, features_of,
                              fuse_cell, rule_action, setup_world)
from sim.common import load_cfg

ROOT = Path(__file__).resolve().parents[1]


def gen_seed(cfg, seed):
    """Yields (feats, action) for every cell decision in one rollout. Scenario is
    derived from the seed so the mix covers clean + attacks."""
    scen_idx = seed % 4
    scenario, bw = [("clean", 0.0), ("byzantine", 0.2), ("byzantine", 0.4), ("correlated", 0.0)][scen_idx]
    rng, world, q, ledger, fp, byz = setup_world(cfg, seed, bw if scenario == "byzantine" else 0.0)
    inject = ROUNDS // 4
    aoi = np.ones((GRID, GRID))
    model = np.full((GRID, GRID), "unknown", dtype=object)
    from sim.fusion import HYPOTHESES
    rows = []
    for t in range(ROUNDS):
        world.step()
        attack = (scenario in ("byzantine", "correlated")) and t >= inject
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
                fused, pcw, vetoed = fuse_cell(cfg, rng, q[voters], claims, truth, ledger, voters)
                feats = features_of(cfg, fused, pcw, vetoed, q[voters], ledger, voters, aoi[i, j])
                action = rule_action(cfg, feats)
                rows.append({"features": feats, "oracle": action, "scenario": scenario})
                ledger.update(np.asarray(voters), vetoed)
                # exact benchmark AoI dynamics
                top = int(np.argmax(fused[:-1]))
                accepted = HYPOTHESES[top] if action != "abstain" else None
                if accepted is not None:
                    model[i, j] = accepted
                    if accepted == truth:
                        aoi[i, j] = 1.0
                elif model[i, j] != truth:
                    aoi[i, j] += 1.0
    return rows


def main():
    cfg = load_cfg()
    out = ROOT / "results" / "manager_dataset.jsonl"
    n_rows = 0
    with out.open("w", encoding="utf-8") as f:
        for seed in range(100, 160):  # 60 rollouts x ~2.5k decisions
            for r in gen_seed(cfg, seed):
                f.write(json.dumps(r) + "\n")
                n_rows += 1
            print(f"[dataset] seed {seed} done ({n_rows} rows)", flush=True)
    print("wrote", out, n_rows, "rows")


if __name__ == "__main__":
    main()
