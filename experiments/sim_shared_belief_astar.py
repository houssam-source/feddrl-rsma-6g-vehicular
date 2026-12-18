"""Simulation: does a shared belief system help — and how does it interact with A*?

Scenario: uRLLC success feedback (ACK/u_k) reaches the BS controller with a delay of
`delay` mini-slots. Without a belief system the controller plans on a stale AoI vector;
with the shared belief, a BS-broadcast belief (success-probability EMA p + last-known
AoI aged by the delay) corrects both the controller state and the A* terminal scoring.

Matrix (identical trained policies, identical episodes):
  A greedy            delay=0   (paper baseline)
  B astar             delay=0   (A* w/ true-reward terminals)
  C astar+belief      delay=0   (belief-expected AoI scoring)
  D greedy            delay=2   (stale AoI state)
  E astar             delay=2   (search over stale information)
  F astar+belief      delay=2   (belief-corrected state + expected-AoI scoring)
  G belief-DQN greedy delay=2   (DQN retrained with the 4-dim belief appended to its state)

Outputs results/benchmarks/shared_belief_astar.json
"""

import copy
import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(1)

import yaml

from agents.astar import AStarScheduler, _true_slot_reward, greedy_schedule
from agents.networks import DDPGActor, MaskedQNetwork
from env.calibration import CalibrationData
from env.vehicular_env import VehicularRSMAEnv
from federated.server import FederatedServer

HERE = Path(__file__).resolve().parent.parent


def run_row(env, q_net, actor, label, episodes, steps, mode, delay=0, score_fn=None,
            scheduler=None):
    utils, ses, ees, aoIs = [], [], [], []
    viol_s = n_sched = 0
    ms = []
    for ep in range(episodes):
        env.reset(seed=91000 + ep)
        # delayed-feedback bookkeeping
        u_hist = deque(maxlen=max(delay, 0) + 1)
        aoi_hist = deque(maxlen=max(delay, 0) + 1)
        p_succ = np.full(env.K_U, 0.8)
        aoi_hist.append(env.aoi.delta.copy())
        for _ in range(steps):
            stale = aoi_hist[0] if delay > 0 else env.aoi.delta
            if mode == "greedy":
                x, wall = greedy_schedule(env, q_net, aoi_override=stale if delay > 0 else None)
            else:
                x, info = scheduler.schedule(aoi_override=stale if delay > 0 else None,
                                             score_fn=score_fn)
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
            # update delayed views
            if delay > 0:
                u_hist.append(m["u_k"][: env.K_U].copy())
                aoi_hist.append(env.aoi.delta.copy())
                if len(u_hist) == u_hist.maxlen:
                    p_succ = 0.9 * p_succ + 0.1 * u_hist[0]
    return {
        "label": label,
        "utility": float(np.mean(utils)),
        "SE": float(np.mean(ses)),
        "EE": float(np.mean(ees)),
        "mean_aoi": float(np.mean(aoIs)),
        "qos_viol_rate": float(viol_s / n_sched) if n_sched else 0.0,
        "decision_ms_mean": float(np.mean(ms)),
        "decision_ms_p95": float(np.percentile(ms, 95)),
    }


def belief_score_fn(delta_hat, p_succ):
    """Terminal scorer: Eq. (44) reward with AoI term = E[Delta+] under the shared belief."""
    def fn(env, actor, x):
        s_ddpg = env.ddpg_state(x)
        a_raw = actor.act(s_ddpg, noise_std=0.0)
        mapped = env.map_action(a_raw)
        H_rb = env.channel.H.transpose(1, 0, 2)
        tx = env.phy.map_continuous_action(mapped, x, H_rb)
        m = env.phy.evaluate(H_rb, x, tx)
        if env.K_U > 0:
            aoi_after = float(np.mean(p_succ * 1.0 + (1.0 - p_succ) * (delta_hat[: env.K_U] + 1.0)))
        else:
            aoi_after = 0.0
        r_t, e_t, d_t = env._normalize_objective(m["SE"], m["EE"], aoi_after)
        utility = float(np.dot(env.weights, [r_t, e_t, -d_t]))
        shortfall = env.qos_shortfall(m["R_user"], m["sched"])
        idle_pen = m["n_idle_rb"] if bool(np.any(~m["sched"])) else 0.0
        return utility - env.dqn_cfg["lambda_q"] * shortfall - env.dqn_cfg["lambda_i"] * idle_pen
    return fn


def main():
    cfg = yaml.safe_load(open(HERE / "config.yaml", encoding="utf-8"))
    out_dir = HERE / "results" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = cfg["objective"]["weights"]["throughput"]
    cal = CalibrationData.load(HERE / "results" / "calibration" / "default__s42" / "calibration")
    acfg = cfg["agents"]["astar"]

    # --- Train base policy (belief off) ---
    print("[sim] training base FedDRL-RSMA (belief off, seed 42) ...", flush=True)
    t0 = time.perf_counter()
    srv = FederatedServer(cfg, 4, 4, "rsma", cal, weights, seed=42)
    res0 = srv.run(verbose=False)
    print(f"[sim] base trained in {time.perf_counter()-t0:.0f}s", flush=True)

    env0 = VehicularRSMAEnv(cfg, 4, 4, mode="rsma", calibration=cal, seed=4242)
    env0.set_weights(weights)
    hidden = cfg["agents"]["hidden_dims"]
    q0 = MaskedQNetwork(env0.dqn_state_dim, env0.max_dqn_actions, hidden)
    a0 = DDPGActor(env0.ddpg_state_dim, env0.act_dim, hidden)
    q0.load_state_dict(res0["dqn_sd"])
    a0.load_state_dict(res0["actor_sd"])
    q0.eval(); a0.eval()
    sched0 = AStarScheduler(env0, q0, a0, acfg["max_nodes"], acfg["early_stop"],
                            use_belief_scoring=False)
    schedB = AStarScheduler(env0, q0, a0, acfg["max_nodes"], acfg["early_stop"],
                            use_belief_scoring=True)

    EP, ST = 12, 32
    rows = {}

    def add(key, **kw):
        t0 = time.perf_counter()
        rows[key] = run_row(env0, q0, a0, key, EP, ST, **kw)
        print(f"[sim] {key}: utility={rows[key]['utility']:.4f} "
              f"aoi={rows[key]['mean_aoi']:.3f} ms={rows[key]['decision_ms_mean']:.2f} "
              f"({time.perf_counter()-t0:.0f}s)", flush=True)

    add("A_greedy_d0", mode="greedy", delay=0)
    add("B_astar_d0", mode="astar", delay=0, scheduler=sched0)
    add("C_astar_belief_d0", mode="astar", delay=0, scheduler=schedB)
    add("D_greedy_d2", mode="greedy", delay=2)

    # E/F need belief-aware scorers driven by the delayed stream; run custom loop
    def run_delay_astar(use_belief):
        utils, aoIs, ms = [], [], []
        for ep in range(EP):
            env0.reset(seed=91000 + ep)
            u_hist = deque(maxlen=3)
            aoi_hist = deque(maxlen=3)
            p_succ = np.full(env0.K_U, 0.8)
            aoi_hist.append(env0.aoi.delta.copy())
            for _ in range(ST):
                stale = aoi_hist[0]
                fn = belief_score_fn(stale, p_succ) if use_belief else None
                x, info = sched0.schedule(aoi_override=stale, score_fn=fn)
                ms.append(info["wall_ms"])
                a_raw = a0.act(env0.ddpg_state(x), noise_std=0.0)
                m = env0.execute(x, a_raw)
                utils.append(m["utility"]); aoIs.append(m["mean_aoi"])
                u_hist.append(m["u_k"][: env0.K_U].copy())
                aoi_hist.append(env0.aoi.delta.copy())
                if len(u_hist) == u_hist.maxlen:
                    p_succ = 0.9 * p_succ + 0.1 * u_hist[0]
        return float(np.mean(utils)), float(np.mean(aoIs)), float(np.mean(ms)), float(np.percentile(ms, 95))

    for key, ub in (("E_astar_d2", False), ("F_astar_belief_d2", True)):
        u, a, m, p = run_delay_astar(ub)
        rows[key] = {"label": key, "utility": u, "mean_aoi": a,
                     "decision_ms_mean": m, "decision_ms_p95": p}
        print(f"[sim] {key}: utility={u:.4f} aoi={a:.3f} ms={m:.2f}", flush=True)

    # --- Train shared-belief DQN (belief appended to DQN+DDPG states) ---
    print("[sim] training shared-belief FedDRL-RSMA (seed 42) ...", flush=True)
    cfg_b = copy.deepcopy(cfg)
    cfg_b["agents"]["shared_belief"]["enabled"] = True
    t0 = time.perf_counter()
    srv_b = FederatedServer(cfg_b, 4, 4, "rsma", cal, weights, seed=42)
    resb = srv_b.run(verbose=False)
    print(f"[sim] belief model trained in {time.perf_counter()-t0:.0f}s", flush=True)

    env_b = VehicularRSMAEnv(cfg_b, 4, 4, mode="rsma", calibration=cal, seed=4242)
    env_b.set_weights(weights)
    qb = MaskedQNetwork(env_b.dqn_state_dim, env_b.max_dqn_actions, hidden)
    ab = DDPGActor(env_b.ddpg_state_dim, env_b.act_dim, hidden)
    qb.load_state_dict(resb["dqn_sd"])
    ab.load_state_dict(resb["actor_sd"])
    qb.eval(); ab.eval()

    # G: belief-DQN under delay=2 (harness overrides the AoI block with the stale vector;
    # the belief vector itself is broadcast in real time, i.e., an upper bound)
    utils, aoIs, ms = [], [], []
    for ep in range(EP):
        env_b.reset(seed=91000 + ep)
        aoi_hist = deque(maxlen=3)
        aoi_hist.append(env_b.aoi.delta.copy())
        for _ in range(ST):
            stale = aoi_hist[0]
            x, wall = greedy_schedule(env_b, qb, aoi_override=stale)
            ms.append(wall)
            a_raw = ab.act(env_b.ddpg_state(x), noise_std=0.0)
            m = env_b.execute(x, a_raw)
            utils.append(m["utility"]); aoIs.append(m["mean_aoi"])
            aoi_hist.append(env_b.aoi.delta.copy())
    rows["G_belief_dqn_greedy_d2"] = {
        "label": "G_belief_dqn_greedy_d2", "utility": float(np.mean(utils)),
        "mean_aoi": float(np.mean(aoIs)), "decision_ms_mean": float(np.mean(ms)),
        "decision_ms_p95": float(np.percentile(ms, 95)),
    }
    print(f"[sim] G_belief_dqn_greedy_d2: utility={rows['G_belief_dqn_greedy_d2']['utility']:.4f} "
          f"aoi={rows['G_belief_dqn_greedy_d2']['mean_aoi']:.3f}", flush=True)

    (out_dir / "shared_belief_astar.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
