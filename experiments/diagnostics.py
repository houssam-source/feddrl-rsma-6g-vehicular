"""Rollout diagnostics for WSDM-style heatmaps and adaptive-aggregation traces."""

import numpy as np
import torch

from agents.baselines import heuristic_analog_phases, heuristic_round_robin_schedule
from agents.networks import DDPGActor, MaskedQNetwork
from env.vehicular_env import VehicularRSMAEnv


def _rollout_records(env: VehicularRSMAEnv, q_net, actor, n_episodes: int, steps: int, seed_base: int):
    records = []
    with torch.no_grad():
        for ep in range(n_episodes):
            env.reset(seed=seed_base + 1000 + ep)
            for t in range(steps):
                if q_net is not None:
                    x = np.zeros((env.B, env.K), dtype=np.float64)
                    p_rem = 1.0
                    for _ in range(env.cfg["agents"]["dqn"]["max_sched_steps"]):
                        mask = env.dqn_action_mask(x, p_rem)
                        if not np.any(mask[:-1]):
                            break
                        a = q_net.act(env.dqn_state(x, p_rem), mask, eps=0.0)
                        if a == env.stop_action:
                            break
                        x, p_rem, done = env.apply_dqn_action(x, p_rem, a)
                        if done:
                            break
                    a_raw = actor.act(env.ddpg_state(x), noise_std=0.0)
                else:
                    x = heuristic_round_robin_schedule(env, rr_offset=ep * steps + t)
                    a_raw = env.heuristic_equal_split(x, equal_power=True)
                    a_raw[: env.phi_dim] = (heuristic_analog_phases(env, x) / np.pi).ravel()
                    a_raw[env.phi_dim] = 4.0
                m = env.execute(x, a_raw)
                stream_power = np.concatenate(
                    [m["tx"]["P_common"][:, None], m["tx"]["P_private"]], axis=1
                )
                records.append({
                    "t": len(records),
                    "schedule": x.tolist(),
                    "stream_power_w": stream_power.tolist(),
                    "common_rate_bps_hz": m["tx"]["C_alloc"].tolist(),
                    "aoi": env.aoi.delta.tolist(),
                    "mean_aoi": float(m["mean_aoi"]),
                    "SE": float(m["SE"]),
                    "EE": float(m["EE"]),
                    "P_tot_w": float(m["P_tot"]),
                    "utility": float(m["utility"]),
                })
    return records


def collect_policy_diagnostics(cfg_s: dict, sc: dict, mode: str, cal, weights, seed: int, dqn_sd: dict, actor_sd: dict, history: list) -> dict:
    hidden = cfg_s["agents"]["hidden_dims"]
    env = VehicularRSMAEnv(cfg_s, sc["n_urllc"], sc["n_embb"], mode=mode, calibration=cal, seed=seed + 90000)
    env.set_weights(weights)
    q_net = MaskedQNetwork(env.dqn_state_dim, env.max_dqn_actions, hidden)
    actor = DDPGActor(env.ddpg_state_dim, env.act_dim, hidden)
    q_net.load_state_dict(dqn_sd)
    actor.load_state_dict(actor_sd)
    q_net.eval()
    actor.eval()
    tcfg = cfg_s["training"]
    records = _rollout_records(env, q_net, actor, n_episodes=2, steps=tcfg["steps_per_episode"], seed_base=seed + 90000)
    return {
        "scenario": sc["name"],
        "mode": mode,
        "weights": list(weights),
        "n_urllc": sc["n_urllc"],
        "n_embb": sc["n_embb"],
        "rollout": records,
        "meta_trace": [
            {
                "round": h["round"],
                "tau": h.get("tau"),
                "next_tau": h.get("next_tau"),
                "aggregated": h.get("aggregated", False),
                "drift_theta": h.get("drift_theta"),
                "drift_psi": h.get("drift_psi"),
                "env_drift": h.get("env_drift"),
                "val_utility": h.get("val_utility"),
            }
            for h in history
        ],
    }


def collect_heuristic_diagnostics(cfg_s: dict, sc: dict, cal, weights, seed: int) -> dict:
    env = VehicularRSMAEnv(cfg_s, sc["n_urllc"], sc["n_embb"], mode="rsma", calibration=cal, seed=seed + 90000)
    env.set_weights(weights)
    tcfg = cfg_s["training"]
    records = _rollout_records(env, None, None, n_episodes=2, steps=tcfg["steps_per_episode"], seed_base=seed + 90000)
    return {
        "scenario": sc["name"],
        "mode": "rsma",
        "weights": list(weights),
        "n_urllc": sc["n_urllc"],
        "n_embb": sc["n_embb"],
        "rollout": records,
        "meta_trace": [],
    }
