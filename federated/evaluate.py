import numpy as np
import torch

from agents.networks import DDPGActor, MaskedQNetwork
from env.vehicular_env import VehicularRSMAEnv


def rollout_greedy(env: VehicularRSMAEnv, q_net: MaskedQNetwork, actor: DDPGActor):
    x = np.zeros((env.B, env.K), dtype=np.float64)
    p_rem = 1.0
    for _ in range(env.cfg["agents"]["dqn"]["max_sched_steps"]):
        mask = env.dqn_action_mask(x, p_rem)
        if not np.any(mask[:-1]):
            break
        s_m = env.dqn_state(x, p_rem)
        a = q_net.act(s_m, mask, eps=0.0)
        if a == env.stop_action:
            break
        x, p_rem, done = env.apply_dqn_action(x, p_rem, a)
        if done:
            break
    s_ddpg = env.ddpg_state(x)
    a_raw = actor.act(s_ddpg, noise_std=0.0)
    return env.execute(x, a_raw)


def evaluate_global(
    cfg: dict,
    n_urllc: int,
    n_embb: int,
    mode: str,
    calibration,
    weights,
    dqn_sd: dict,
    actor_sd: dict,
    seed_base: int,
    n_episodes: int,
    steps_per_episode: int,
) -> dict:
    env = VehicularRSMAEnv(cfg, n_urllc=n_urllc, n_embb=n_embb, mode=mode, calibration=calibration, seed=seed_base)
    env.set_weights(weights)
    hidden = cfg["agents"]["hidden_dims"]
    q_net = MaskedQNetwork(env.dqn_state_dim, env.max_dqn_actions, hidden)
    actor = DDPGActor(env.ddpg_state_dim, env.act_dim, hidden)
    q_net.load_state_dict(dqn_sd)
    actor.load_state_dict(actor_sd)
    q_net.eval()
    actor.eval()

    utils, ses, ees, aoIs, rt, et, dt, c_sums, p_tots = [], [], [], [], [], [], [], [], []
    viol_slots, sched_slots = 0, 0
    urllc_succ, urllc_total = 0, 0
    with torch.no_grad():
        for ep in range(n_episodes):
            env.reset(seed=seed_base + 1000 + ep)
            for _ in range(steps_per_episode):
                m = rollout_greedy(env, q_net, actor)
                utils.append(m["utility"])
                ses.append(m["SE"])
                ees.append(m["EE"])
                aoIs.append(m["mean_aoi"])
                rt.append(m["R_tilde"])
                et.append(m["EE_tilde"])
                dt.append(m["AoI_tilde"])
                c_sums.append(m["C_sum"])
                p_tots.append(m["P_tot"])
                viol_slots += int(np.sum(m["qos_viol"]))
                sched_slots += m["n_sched"]
                if env.K_U > 0:
                    urllc_succ += int(np.sum(m["u_k"][: env.K_U]))
                    urllc_total += env.K_U

    return {
        "utility": float(np.mean(utils)),
        "SE": float(np.mean(ses)),
        "EE": float(np.mean(ees)),
        "mean_aoi": float(np.mean(aoIs)),
        "R_tilde": float(np.mean(rt)),
        "EE_tilde": float(np.mean(et)),
        "AoI_tilde": float(np.mean(dt)),
        "C_sum_mbps": float(np.mean(c_sums) / 1e6),
        "P_tot_w": float(np.mean(p_tots)),
        "qos_viol_rate": float(viol_slots / sched_slots) if sched_slots > 0 else 0.0,
        "urllc_delivery_rate": float(urllc_succ / urllc_total) if urllc_total > 0 else 1.0,
    }
