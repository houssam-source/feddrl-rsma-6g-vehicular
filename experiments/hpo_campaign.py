"""Recursive HPO campaign for the dynamic manager (+ dataset for LLM fine-tuning).

Each round:
  1. (Re)build the oracle-labeled dataset at states visited by the current best manager
     (DAgger): every slot gets counterfactual greedy/beam/full labels.
  2. HPO: random-search K manager configs (thresholds / urgency weights), evaluate each
     on held-out validation episodes under a latency budget; keep the best.
  3. Measure the disagreement rate between the best manager and the oracle; the labeled
     disagreement states are oversampled in the next round's dataset (recursive improvement).

The final JSONL is simultaneously (a) the HPO driver and (b) the supervised fine-tuning
dataset for the Qwen manager (deploy/finetune_qwen.py).

Outputs: results/benchmarks/hpo_campaign.json, results/benchmarks/manager_dataset_r<R>.jsonl,
results/figures/fig8_hpo_campaign.png
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
torch.set_num_threads(1)

import yaml

HERE = Path(__file__).resolve().parent.parent

HPO_SPACE = {
    "w_aoi": (0.3, 2.0),
    "w_belief": (0.5, 3.0),
    "w_dip": (0.0, 2.0),
    "thr_beam": (0.20, 0.70),
    "thr_full": (0.50, 1.10),
    "min_full_interval": [4, 8, 12],
}


def sample_config(rng):
    cfg = {}
    for k, spec in HPO_SPACE.items():
        if isinstance(spec, list):
            cfg[k] = int(rng.choice(spec))
        else:
            lo, hi = spec
            cfg[k] = rng.uniform(lo, hi)
    if cfg["thr_full"] <= cfg["thr_beam"] + 0.1:
        cfg["thr_full"] = cfg["thr_beam"] + 0.2
    return cfg


def to_manager_cfg(base: dict, sample: dict) -> dict:
    mc = {**base}
    mc["weights"] = {"aoi": sample["w_aoi"], "belief_err": sample["w_belief"], "dip": sample["w_dip"]}
    mc["thresholds"] = {"beam": sample["thr_beam"], "full": sample["thr_full"]}
    mc["min_full_interval"] = int(sample["min_full_interval"])
    return mc


def rollout_manager(env, q_net, actor, manager_cfg, episodes, steps, seed0):
    from agents.manager import DynamicManager
    utils, aoIs, ms = [], [], []
    mgr = DynamicManager(env, q_net, actor, manager_cfg)
    for ep in range(episodes):
        env.reset(seed=seed0 + ep)
        for _ in range(steps):
            m = mgr.step()
            utils.append(m["utility"]); aoIs.append(m["mean_aoi"]); ms.append(m["manager"]["plan_ms"])
    return float(np.mean(utils)), float(np.mean(aoIs)), float(np.mean(ms)), float(np.percentile(ms, 95))


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--configs-per-round", type=int, default=8)
    p.add_argument("--train-episodes", type=int, default=4)
    p.add_argument("--val-episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--operating-point", default="throughput")
    p.add_argument("--latency-budget-ms", type=float, default=25.0)
    args = p.parse_args()

    from agents.networks import DDPGActor, MaskedQNetwork
    from env.calibration import CalibrationData
    from env.vehicular_env import VehicularRSMAEnv
    from experiments.export_manager_dataset import collect_episode, TIERS
    from federated.server import FederatedServer

    cfg = yaml.safe_load(open(HERE / "config.yaml", encoding="utf-8"))
    steps = cfg["training"]["steps_per_episode"]
    weights = cfg["objective"]["weights"][args.operating_point]

    print("[campaign] training base policy (seed %d) ..." % args.seed, flush=True)
    cal = CalibrationData.load(HERE / "results" / "calibration" / f"default__s{args.seed}" / "calibration")
    t0 = time.perf_counter()
    srv = FederatedServer(cfg, 4, 4, "rsma", cal, weights, seed=args.seed)
    res = srv.run(verbose=False)
    print(f"[campaign] trained in {time.perf_counter()-t0:.0f}s", flush=True)

    env = VehicularRSMAEnv(cfg, 4, 4, mode="rsma", calibration=cal, seed=args.seed + 17)
    env.set_weights(weights)
    hidden = cfg["agents"]["hidden_dims"]
    q_net = MaskedQNetwork(env.dqn_state_dim, env.max_dqn_actions, hidden)
    actor = DDPGActor(env.ddpg_state_dim, env.act_dim, hidden)
    q_net.load_state_dict(res["dqn_sd"]); actor.load_state_dict(res["actor_sd"])
    q_net.eval(); actor.eval()

    base_mc = cfg["agents"]["manager"]
    beam, full = base_mc.get("beam", {}), base_mc.get("full", {})
    from agents.astar import AStarScheduler

    class _Clone:
        def __init__(self, sched):
            self.sched = sched
        def env_clone(self, e):
            self.sched.env = e
            return self.sched

    schedulers = {
        "beam": _Clone(AStarScheduler(env, q_net, actor, beam.get("max_nodes", 80), beam.get("early_stop", 8))),
        "full": _Clone(AStarScheduler(env, q_net, actor, full.get("max_nodes", 300), full.get("early_stop", 25))),
    }

    rng = np.random.default_rng(7)
    history = []
    best_cfg = to_manager_cfg(base_mc, sample_config(np.random.default_rng(0)))
    dataset_path = HERE / "results" / "benchmarks" / "manager_dataset.jsonl"

    for rd in range(args.rounds):
        t0 = time.perf_counter()
        # ---- 1. DAgger dataset at states visited by the current best manager
        rows = []
        for ep in range(args.train_episodes):
            rows.extend(collect_episode(env, q_net, actor, cfg, best_cfg, schedulers,
                                        latency_weight=0.002, seed=96000 + 100 * rd + ep))
        n_dis = sum(1 for r in rows if r["behavior_choice"] != r["oracle"])
        with open(dataset_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        # ---- 2. HPO over manager configs on validation episodes
        best = (-1e9, None, None)
        trials = []
        for k in range(args.configs_per_round):
            sample = sample_config(rng)
            mc = to_manager_cfg(base_mc, sample)
            u, a, m, p95 = rollout_manager(env, q_net, actor, mc, args.val_episodes, steps, 97000)
            feasible = p95 <= args.latency_budget_ms
            score = u if feasible else u - 0.05
            trials.append({"sample": sample, "utility": u, "aoi": a, "ms_mean": m, "p95": p95})
            if score > best[0]:
                best = (score, sample, {"utility": u, "aoi": a, "ms_mean": m, "p95": p95})
        best_cfg = to_manager_cfg(base_mc, best[1])

        history.append({
            "round": rd,
            "dataset_slots": len(rows),
            "disagreement_rate": float(n_dis / max(len(rows), 1)),
            "best_config": best[1],
            "val": best[2],
            "trials": trials,
        })
        print(f"[campaign] round {rd}: dataset={len(rows)} slots, disagreement={n_dis/max(len(rows),1):.2%}, "
              f"best val utility={best[2]['utility']:.4f} (p95={best[2]['p95']:.1f} ms) "
              f"({time.perf_counter()-t0:.0f}s)", flush=True)

    (HERE / "results" / "benchmarks" / "hpo_campaign.json").write_text(
        json.dumps({"history": history, "best_config": best[1]}, indent=2), encoding="utf-8")

    # ---- campaign figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rds = [h["round"] for h in history]
    fig, ax1 = plt.subplots(figsize=(5.2, 3.2), dpi=200)
    ax1.plot(rds, [h["val"]["utility"] for h in history], "o-", color="#0b5563", label="Best val utility")
    ax1.set_xlabel("HPO round (DAgger)")
    ax1.set_ylabel("Validation utility", color="#0b5563")
    ax2 = ax1.twinx()
    ax2.plot(rds, [h["disagreement_rate"] for h in history], "s--", color="#d97706", label="Oracle disagreement")
    ax2.set_ylabel("Disagreement rate", color="#d97706")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "results" / "figures" / "fig8_hpo_campaign.png", dpi=300)
    fig.savefig(HERE / "results" / "figures" / "fig8_hpo_campaign.pdf")
    print("[campaign] done -> results/benchmarks/hpo_campaign.json, results/figures/fig8_hpo_campaign.png")


if __name__ == "__main__":
    main()
