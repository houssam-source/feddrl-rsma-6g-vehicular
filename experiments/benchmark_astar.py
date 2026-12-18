"""Benchmark: greedy DQN (paper's inference policy) vs. A* best-first scheduler.

Uses the production `agents/astar.py`. Trains one FedDRL-RSMA policy (seed 42), then
evaluates both policies on identical held-out episodes (same seeds), reporting utility,
SE, EE, AoI, QoS violation, and per-slot decision latency.

Outputs results/benchmarks/astar_qstar.json
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(1)

import yaml

from agents.astar import AStarScheduler, greedy_schedule
from agents.networks import DDPGActor, MaskedQNetwork
from env.calibration import CalibrationData
from env.vehicular_env import VehicularRSMAEnv
from federated.server import FederatedServer

HERE = Path(__file__).resolve().parent.parent


def run_policy(env, q_net, actor, episodes, steps, mode, scheduler=None):
    utils, ses, ees, aoIs = [], [], [], []
    viol_s = n_sched = 0
    ms = []
    for ep in range(episodes):
        env.reset(seed=91000 + ep)
        for _ in range(steps):
            if mode == "greedy":
                x, wall = greedy_schedule(env, q_net)
            else:
                x, info = scheduler.schedule()
                wall = info["wall_ms"]
            ms.append(wall)
            a_raw = actor.act(env.ddpg_state(x), noise_std=0.0)
            m = env.execute(x, a_raw)
            utils.append(m["utility"])
            ses.append(m["SE"])
            ees.append(m["EE"])
            aoIs.append(m["mean_aoi"])
            viol_s += int(np.sum(m["qos_viol"]))
            n_sched += m["n_sched"]
    return {
        "utility": float(np.mean(utils)),
        "SE": float(np.mean(ses)),
        "EE": float(np.mean(ees)),
        "mean_aoi": float(np.mean(aoIs)),
        "qos_viol_rate": float(viol_s / n_sched) if n_sched else 0.0,
        "decision_ms_mean": float(np.mean(ms)),
        "decision_ms_p95": float(np.percentile(ms, 95)),
        "decision_ms_max": float(np.max(ms)),
    }


def main():
    cfg = yaml.safe_load(open(HERE / "config.yaml", encoding="utf-8"))
    out_dir = HERE / "results" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    cal = CalibrationData.load(HERE / "results" / "calibration" / "default__s42" / "calibration")
    weights = cfg["objective"]["weights"]["throughput"]
    acfg = cfg["agents"]["astar"]

    print("[bench] training FedDRL-RSMA (seed 42, R=100) ...", flush=True)
    t0 = time.perf_counter()
    srv = FederatedServer(cfg, 4, 4, "rsma", cal, weights, seed=42)
    res = srv.run(verbose=False)
    print(f"[bench] trained in {time.perf_counter() - t0:.0f}s", flush=True)

    env = VehicularRSMAEnv(cfg, 4, 4, mode="rsma", calibration=cal, seed=4242)
    env.set_weights(weights)
    hidden = cfg["agents"]["hidden_dims"]
    q_net = MaskedQNetwork(env.dqn_state_dim, env.max_dqn_actions, hidden)
    actor = DDPGActor(env.ddpg_state_dim, env.act_dim, hidden)
    q_net.load_state_dict(res["dqn_sd"])
    actor.load_state_dict(res["actor_sd"])
    q_net.eval()
    actor.eval()

    scheduler = AStarScheduler(env, q_net, actor, acfg["max_nodes"], acfg["early_stop"],
                               use_belief_scoring=bool(acfg.get("use_belief_scoring", False)))

    EP, ST = 20, 32
    results = {}
    for mode in ("greedy", "astar"):
        t0 = time.perf_counter()
        results[mode] = run_policy(env, q_net, actor, EP, ST, mode, scheduler)
        print(f"[bench] {mode}: {results[mode]}", flush=True)
        print(f"[bench]   ({time.perf_counter() - t0:.0f}s for {EP}x{ST} slots)", flush=True)

    env.reset(seed=777)
    results["astar_nodes_expanded_sample"] = [
        scheduler.schedule()[1]["nodes"] for _ in range(5)
    ]
    results["space"] = {
        "dqn_state_dim": int(env.dqn_state_dim),
        "n_dqn_actions": int(env.max_dqn_actions),
        "max_assignments_per_slot": int(cfg["agents"]["dqn"]["max_sched_steps"]),
        "ddpg_action_dim": int(env.act_dim),
        "decision_interval_ms": float(cfg["system"]["mini_slot_duration_s"] * 1e3),
        "train_time_s_seed42": float(res["test_metrics"]["train_time_s"]),
    }

    (out_dir / "astar_qstar.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
