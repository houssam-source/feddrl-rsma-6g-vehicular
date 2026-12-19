"""Export oracle-labeled manager datasets for HPO campaigns and LLM fine-tuning.

For each visited mini-slot, the *counterfactual* outcome of every controller tier
(greedy / A*-beam / A*-full) is measured by deep-copying the environment, executing one
step with each tier, and keeping the clone matching the behavior controller. The oracle
label is the tier maximizing utility minus a latency cost:

    oracle = argmax_tier [ utility(tier) - latency_weight * ms(tier) ]

Output: JSONL rows {features, oracle, utilities, ms, weights} in results/benchmarks/.
"""

import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
torch.set_num_threads(1)

import yaml

from agents.astar import AStarScheduler, greedy_schedule
from agents.networks import DDPGActor, MaskedQNetwork

HERE = Path(__file__).resolve().parent.parent

TIERS = ("greedy", "beam", "full")


def label_slot(env, q_net, actor, schedulers, latency_weight):
    """Counterfactual one-step labels for all tiers at the current state."""
    labels = {}
    for tier in TIERS:
        e = copy.deepcopy(env)
        t0 = time.perf_counter()
        if tier == "greedy":
            x, _ = greedy_schedule(e, q_net)
        else:
            x, _ = schedulers[tier].env_clone(e).schedule()
        a_raw = actor.act(e.ddpg_state(x), noise_std=0.0)
        m = e.execute(x, a_raw)
        ms = (time.perf_counter() - t0) * 1e3
        labels[tier] = {"utility": float(m["utility"]), "ms": float(ms)}
    scores = {t: labels[t]["utility"] - latency_weight * labels[t]["ms"] for t in TIERS}
    oracle = max(scores, key=scores.get)
    return labels, oracle


def collect_episode(env, q_net, actor, cfg, behavior, schedulers, latency_weight, seed):
    """Roll out `behavior` controller; at each slot record features + counterfactual labels."""
    from agents.manager import DynamicManager
    rows = []
    mgr = DynamicManager(env, q_net, actor, behavior) if isinstance(behavior, dict) else None
    env.reset(seed=seed)
    aoi_prev = None
    for _ in range(cfg["training"]["steps_per_episode"]):
        if env.K_U > 0:
            aoi_norm = np.minimum(env.aoi.delta[: env.K_U] / env.aoi.delta_clip, 1.0)
            feat_aoi = float(np.mean(aoi_norm))
            slope = float(np.mean(aoi_norm - aoi_prev)) if aoi_prev is not None else 0.0
            aoi_prev = aoi_norm
            belief_err = float(np.mean(np.abs(env.belief.expected_aoi(env.aoi.delta) - env.aoi.delta[: env.K_U]) / env.aoi.delta_clip))
        else:
            feat_aoi = slope = belief_err = 0.0
        labels, oracle = label_slot(env, q_net, actor, schedulers, latency_weight)
        chosen = mgr.step()["manager"]["controller"] if mgr is not None else None
        rows.append({
            "features": {"aoi": feat_aoi, "aoi_slope": slope, "belief_err": belief_err},
            "oracle": oracle,
            "utilities": {t: labels[t]["utility"] for t in TIERS},
            "ms": {t: labels[t]["ms"] for t in TIERS},
            "behavior_choice": chosen,
        })
    return rows


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--operating-point", default="throughput")
    p.add_argument("--latency-weight", type=float, default=0.002)
    p.add_argument("--out", default="results/benchmarks/manager_dataset_r0.jsonl")
    args = p.parse_args()

    cfg = yaml.safe_load(open(HERE / "config.yaml", encoding="utf-8"))
    from env.calibration import CalibrationData
    from env.vehicular_env import VehicularRSMAEnv
    from federated.server import FederatedServer

    cal = CalibrationData.load(HERE / "results" / "calibration" / f"default__s{args.seed}" / "calibration")
    weights = cfg["objective"]["weights"][args.operating_point]
    srv = FederatedServer(cfg, 4, 4, "rsma", cal, weights, seed=args.seed)
    res = srv.run(verbose=False)

    env = VehicularRSMAEnv(cfg, 4, 4, mode="rsma", calibration=cal, seed=args.seed + 17)
    env.set_weights(weights)
    hidden = cfg["agents"]["hidden_dims"]
    q_net = MaskedQNetwork(env.dqn_state_dim, env.max_dqn_actions, hidden)
    actor = DDPGActor(env.ddpg_state_dim, env.act_dim, hidden)
    q_net.load_state_dict(res["dqn_sd"]); actor.load_state_dict(res["actor_sd"])
    q_net.eval(); actor.eval()

    mc = cfg["agents"]["manager"]
    beam, full = mc.get("beam", {}), mc.get("full", {})
    base_beam = AStarScheduler(env, q_net, actor, beam.get("max_nodes", 80), beam.get("early_stop", 8))
    base_full = AStarScheduler(env, q_net, actor, full.get("max_nodes", 300), full.get("early_stop", 25))

    class _Clone:
        def __init__(self, sched):
            self.sched = sched
        def env_clone(self, e):
            self.sched.env = e
            return self.sched

    schedulers = {"beam": _Clone(AStarScheduler(env, q_net, actor, beam.get("max_nodes", 80), beam.get("early_stop", 8))),
                  "full": _Clone(AStarScheduler(env, q_net, actor, full.get("max_nodes", 300), full.get("early_stop", 25)))}

    behavior = {**mc, "weights": {"aoi": 1.0, "belief_err": 2.0, "dip": 1.0}}
    out_path = HERE / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for ep in range(args.episodes):
            rows = collect_episode(env, q_net, actor, cfg, behavior, schedulers,
                                   args.latency_weight, seed=96000 + ep)
            for r in rows:
                f.write(json.dumps(r) + "\n")
                n += 1
    agree = sum(1 for _ in [0])  # placeholder
    print(f"[dataset] wrote {n} labeled slots -> {out_path}")


if __name__ == "__main__":
    main()
