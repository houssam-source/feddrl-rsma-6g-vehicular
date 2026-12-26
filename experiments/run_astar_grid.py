"""Monte Carlo grid: A* controllers evaluated under the paper's full test protocol.

For each (operating_point, seed): trains FedDRL-RSMA once, then evaluates four
controllers on the SAME held-out test protocol used for all paper results
(seed_base = seed + 90000, test_episodes x steps_per_episode):
  - "FedDRL-RSMA"             greedy DQN (reference; matches the main suite)
  - "FedDRL-RSMA (A*)"        A* best-first scheduler (agents/astar.py)
  - "FedDRL-RSMA (A*+belief)" A* with belief-expected AoI terminal scoring
  - "FedDRL-RSMA (A*, d=2)"   A* with 2-slot delayed AoI feedback (stale state)

Writes one results/raw/*.json per controller so experiments/evaluate.build_summary
merges them with the 330-run paper suite (means/CI across seeds).

Usage: python -m experiments.run_astar_grid [--workers 12] [--scenarios default,K12_v140]
"""

import copy
import json
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import yaml

HERE = Path(__file__).resolve().parent.parent

METHODS = [
    ("FedDRL-RSMA", "greedy"),
    ("FedDRL-RSMA (A*)", "astar"),
    ("FedDRL-RSMA (A*+Q)", "astar_q"),
    ("FedDRL-RSMA (A*+belief)", "astar_belief"),
    ("FedDRL-RSMA (A*, d=2)", "astar_d2"),
    ("FedDRL-RSMA (managed)", "managed"),
]

SLUGS = {
    "FedDRL-RSMA": "feddrl-rsma",
    "FedDRL-RSMA (A*)": "feddrl-rsma-astar",
    "FedDRL-RSMA (A*+Q)": "feddrl-rsma-astar-q",
    "FedDRL-RSMA (A*+belief)": "feddrl-rsma-astar-belief",
    "FedDRL-RSMA (A*, d=2)": "feddrl-rsma-astar-d2",
    "FedDRL-RSMA (managed)": "feddrl-rsma-managed",
}


def evaluate_controller(env, q_net, actor, cfg, variant, seed):
    """Paper test protocol (mirrors federated/evaluate.evaluate_global) with controller
    selection and per-slot decision timing. Returns metrics dict."""
    from agents.astar import AStarScheduler, greedy_schedule
    from agents.manager import DynamicManager

    acfg = cfg["agents"]["astar"]
    scheduler = AStarScheduler(env, q_net, actor, acfg["max_nodes"], acfg["early_stop"],
                               use_belief_scoring=(variant == "astar_belief"),
                               score_mode="value" if variant == "astar_q" else "reward")
    manager = DynamicManager(env, q_net, actor, cfg["agents"].get("manager", {})) if variant == "managed" else None
    seed_base = seed + 90000
    tcfg = cfg["training"]
    utils, ses, ees, aoIs = [], [], [], []
    rt, et, dt = [], [], []
    viol_s = n_sched = ur_succ = ur_tot = 0
    csum, ptots = [], []
    ms = []
    delay = 2 if variant == "astar_d2" else 0
    mix_total = {"greedy": 0, "beam": 0, "full": 0}

    with torch.no_grad():
        for ep in range(tcfg["test_episodes"]):
            env.reset(seed=seed_base + 1000 + ep)
            aoi_hist = deque(maxlen=delay + 1) if delay > 0 else None
            if aoi_hist is not None:
                aoi_hist.append(env.aoi.delta.copy())
            for _ in range(tcfg["steps_per_episode"]):
                if variant == "managed":
                    m = manager.step()
                    ms.append(m["manager"]["plan_ms"])
                    mix_total[m["manager"]["controller"]] += 1
                else:
                    stale = aoi_hist[0] if delay > 0 else None
                    if variant == "greedy":
                        x, wall = greedy_schedule(env, q_net, aoi_override=stale)
                    else:
                        x, info = scheduler.schedule(aoi_override=stale)
                        wall = info["wall_ms"]
                    ms.append(wall)
                    a_raw = actor.act(env.ddpg_state(x), noise_std=0.0)
                    m = env.execute(x, a_raw)
                utils.append(m["utility"]); ses.append(m["SE"]); ees.append(m["EE"])
                aoIs.append(m["mean_aoi"]); rt.append(m["R_tilde"]); et.append(m["EE_tilde"]); dt.append(m["AoI_tilde"])
                csum.append(m["C_sum"]); ptots.append(m["P_tot"])
                viol_s += int(np.sum(m["qos_viol"])); n_sched += m["n_sched"]
                if env.K_U > 0:
                    ur_succ += int(np.sum(m["u_k"][: env.K_U])); ur_tot += env.K_U
                if aoi_hist is not None:
                    aoi_hist.append(env.aoi.delta.copy())

    out = {
        "utility": float(np.mean(utils)),
        "SE": float(np.mean(ses)),
        "EE": float(np.mean(ees)),
        "mean_aoi": float(np.mean(aoIs)),
        "R_tilde": float(np.mean(rt)),
        "EE_tilde": float(np.mean(et)),
        "AoI_tilde": float(np.mean(dt)),
        "C_sum_mbps": float(np.mean(csum) / 1e6),
        "P_tot_w": float(np.mean(ptots)),
        "qos_viol_rate": float(viol_s / n_sched) if n_sched > 0 else 0.0,
        "urllc_delivery_rate": float(ur_succ / ur_tot) if ur_tot > 0 else 1.0,
        "decision_ms_mean": float(np.mean(ms)),
        "decision_ms_p95": float(np.percentile(ms, 95)),
        "total_ul_bytes": 0.0, "total_dl_bytes": 0.0, "total_comm_bytes": 0.0,
        "n_aggregations": 0, "train_time_s": 0.0,
    }
    if manager is not None:
        n = max(sum(mix_total.values()), 1)
        out["manager_mix"] = {k: v / n for k, v in mix_total.items()}
    return out


def run_one(job):
    scenario, op, seed = job
    import torch as _t
    _t.set_num_threads(1)
    from agents.networks import DDPGActor, MaskedQNetwork
    from env.calibration import CalibrationData, calibrate_environment
    from env.vehicular_env import VehicularRSMAEnv
    from federated.server import FederatedServer
    from experiments.runner import apply_scenario, scenario_spec

    cfg = yaml.safe_load(open(HERE / "config.yaml", encoding="utf-8"))
    sc = scenario_spec(cfg, scenario)
    cfg_s = apply_scenario(cfg, sc)
    weights = cfg_s["objective"]["weights"][op]

    cal_dir = HERE / "results" / "calibration" / f"{scenario}__s{seed}"
    try:
        cal = CalibrationData.load(cal_dir / "calibration")
    except Exception:
        cal_dir.mkdir(parents=True, exist_ok=True)
        cal = calibrate_environment(cfg_s, sc["n_urllc"], sc["n_embb"], seed=seed, out_dir=cal_dir)

    t0 = time.perf_counter()
    srv = FederatedServer(cfg_s, sc["n_urllc"], sc["n_embb"], "rsma", cal, weights, seed=seed)
    res = srv.run(verbose=False)
    train_s = time.perf_counter() - t0

    env = VehicularRSMAEnv(cfg_s, sc["n_urllc"], sc["n_embb"], mode="rsma", calibration=cal, seed=seed + 4242)
    env.set_weights(weights)
    hidden = cfg_s["agents"]["hidden_dims"]
    q_net = MaskedQNetwork(env.dqn_state_dim, env.max_dqn_actions, hidden)
    actor = DDPGActor(env.ddpg_state_dim, env.act_dim, hidden)
    q_net.load_state_dict(res["dqn_sd"]); actor.load_state_dict(res["actor_sd"])
    q_net.eval(); actor.eval()

    out = []
    for method, variant in METHODS:
        m = evaluate_controller(env, q_net, actor, cfg_s, variant, seed)
        if variant == "greedy":
            m["train_time_s"] = float(train_s)
            m["total_ul_bytes"] = float(res["test_metrics"]["total_ul_bytes"])
            m["total_dl_bytes"] = float(res["test_metrics"]["total_dl_bytes"])
            m["total_comm_bytes"] = float(res["test_metrics"]["total_comm_bytes"])
            m["n_aggregations"] = int(res["test_metrics"]["n_aggregations"])
        record = {
            "run_id": f"{scenario}__{op}__{SLUGS[method]}__s{seed}",
            "scenario": scenario,
            "operating_point": op,
            "method": method,
            "seed": int(seed),
            "weights": list(weights),
            "mode": "rsma",
            "fixed_tau": None,
            "full_model_fl": False,
            "n_urllc": sc["n_urllc"],
            "n_embb": sc["n_embb"],
            "speed_min_kmh": sc["speed_min_kmh"],
            "speed_max_kmh": sc["speed_max_kmh"],
            "wall_time_s": 0.0,
            "test_metrics": m,
            "history": [],
            "agg_log": [],
            "anchors": cal.anchors,
        }
        rp = HERE / "results" / "raw" / f"{record['run_id']}.json"
        rp.write_text(json.dumps(record), encoding="utf-8")
        out.append((record["run_id"], "done"))
    return scenario, op, seed, out


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--scenarios", default="default,K12_v140")
    p.add_argument("--ops", default="")
    p.add_argument("--seeds", default="")
    args = p.parse_args()

    cfg = yaml.safe_load(open(HERE / "config.yaml", encoding="utf-8"))
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [int(s) for s in cfg["seed_list"]]
    ops = ["throughput", "energy", "freshness"]
    scenarios = args.scenarios.split(",")
    ops_for = lambda sc: ([o for o in ops if o in args.ops.split(",")] if args.ops
                          else (ops if sc == "default" else ["throughput", "freshness"]))
    jobs = [(sc, op, s) for sc in scenarios for op in ops_for(sc) for s in seeds]
    print(f"[astar-grid] {len(jobs)} jobs x {len(METHODS)} controllers, {args.workers} workers", flush=True)

    (HERE / "results" / "raw").mkdir(parents=True, exist_ok=True)

    # Precompute per-(scenario, seed) calibrations in the parent process (no worker race)
    from env.calibration import calibrate_environment
    from experiments.runner import apply_scenario, scenario_spec
    for sc_name in scenarios:
        sc = scenario_spec(cfg, sc_name)
        cfg_s = apply_scenario(cfg, sc)
        for seed in seeds:
            cal_dir = HERE / "results" / "calibration" / f"{sc_name}__s{seed}"
            try:
                CalibrationData.load(cal_dir / "calibration")
            except Exception:
                cal_dir.mkdir(parents=True, exist_ok=True)
                calibrate_environment(cfg_s, sc["n_urllc"], sc["n_embb"], seed=seed, out_dir=cal_dir)
        print(f"[astar-grid] calibration ready: {sc_name}", flush=True)

    n_done = 0
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, j) for j in jobs]
        for fut in as_completed(futs):
            sc, op, seed, out = fut.result()
            n_done += 1
            status = ",".join(f"{rid.split('__')[2]}:{st}" for rid, st in out)
            print(f"[{n_done}/{len(jobs)}] {sc}/{op}/s{seed} {status} ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"[astar-grid] finished in {time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
