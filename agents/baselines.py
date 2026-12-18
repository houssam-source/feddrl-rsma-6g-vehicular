import time

import numpy as np

from env.vehicular_env import VehicularRSMAEnv
from federated.aggregation import state_dict_numel, weighted_fedavg
from federated.client import FederatedClient
from federated.evaluate import evaluate_global, rollout_greedy
from .feddqn import FedDQNAgent
from .fedddpg import FedDDPGAgent


def heuristic_round_robin_schedule(env: VehicularRSMAEnv, rr_offset: int = 0):
    x = np.zeros((env.B, env.K), dtype=np.float64)
    p_rem = 1.0
    user_order = [(rr_offset + i) % env.K for i in range(env.K)]
    progress = True
    while progress:
        progress = False
        mask = env.dqn_action_mask(x, p_rem)
        for k in user_order:
            cand = [b * env.K + k for b in range(env.B) if mask[b * env.K + k]]
            if cand:
                b = cand[rr_offset % len(cand)]
                x, p_rem, _ = env.apply_dqn_action(x, p_rem, b)
                progress = True
                break
    return x


def heuristic_analog_phases(env: VehicularRSMAEnv, x: np.ndarray) -> np.ndarray:
    N = env.cfg["system"]["N_antennas"]
    N_RF = env.N_RF
    H = env.channel.H
    sched_users = np.flatnonzero(x.sum(axis=0) > 0)
    phi = np.zeros((N, N_RF), dtype=np.float64)
    if sched_users.size == 0:
        return phi
    avg_power = np.mean(np.abs(H[sched_users]) ** 2, axis=(1, 2))
    top_users = sched_users[np.argsort(avg_power)[::-1][:N_RF]]
    ant = np.arange(N)
    for r in range(N_RF):
        k = top_users[r % len(top_users)]
        y = env.channel.y_pos[k]
        d = max(env.channel.distance[k], 1e-6)
        sin_theta = np.clip(y / d, -0.9999, 0.9999)
        phi[:, r] = -np.pi * ant * sin_theta
    return phi


def run_heuristic(
    cfg: dict,
    n_urllc: int,
    n_embb: int,
    calibration,
    weights,
    seed: int,
    mode: str = "rsma",
) -> dict:
    tcfg = cfg["training"]
    env = VehicularRSMAEnv(cfg, n_urllc=n_urllc, n_embb=n_embb, mode=mode, calibration=calibration, seed=seed + 90000)
    env.set_weights(weights)

    utils, ses, ees, aoIs, rt, et, dt, c_sums, p_tots = [], [], [], [], [], [], [], [], []
    viol_slots, sched_slots = 0, 0
    urllc_succ, urllc_total = 0, 0
    for ep in range(tcfg["test_episodes"]):
        env.reset(seed=seed + 91000 + ep)
        for t in range(tcfg["steps_per_episode"]):
            x = heuristic_round_robin_schedule(env, rr_offset=ep * tcfg["steps_per_episode"] + t)
            raw = env.heuristic_equal_split(x, equal_power=True)
            raw[: env.phi_dim] = (heuristic_analog_phases(env, x) / np.pi).ravel()
            raw[env.phi_dim] = 4.0
            m = env.execute(x, raw)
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
        "total_ul_bytes": 0.0,
        "total_dl_bytes": 0.0,
        "total_comm_bytes": 0.0,
        "n_aggregations": 0,
        "train_time_s": 0.0,
    }


class CentralizedDRL:
    def __init__(
        self,
        cfg: dict,
        n_urllc: int,
        n_embb: int,
        mode: str,
        calibration,
        weights,
        seed: int,
    ):
        self.cfg = cfg
        self.K = n_urllc + n_embb
        self.n_urllc = n_urllc
        self.n_embb = n_embb
        self.mode = mode
        self.calibration = calibration
        self.weights = np.asarray(weights, dtype=np.float64)
        self.seed = seed
        self.rng = np.random.default_rng(seed + 777)

        self.agent = FederatedClient(
            0, cfg, n_urllc, n_embb, mode, calibration, weights, seed, None, None, False
        )
        self.dqn = self.agent.dqn
        self.ddpg = self.agent.ddpg
        self.envs = [
            VehicularRSMAEnv(
                cfg, n_urllc=n_urllc, n_embb=n_embb, mode=mode, calibration=calibration, seed=seed + v * 131
            )
            for v in range(self.K)
        ]
        for e in self.envs:
            e.set_weights(weights)
        self.pending = [None] * self.K
        self.episode_horizon = cfg["training"]["steps_per_episode"] * 2

        bits = cfg["federated"]["bits_per_param"]
        self.traj_floats = (
            2 * self.envs[0].dqn_state_dim
            + 1
            + 2 * self.envs[0].ddpg_state_dim
            + self.envs[0].act_dim
        )
        self.traj_bytes_per_step = self.traj_floats * (bits / 8.0)
        self.model_bytes = (
            state_dict_numel(self.dqn.online.state_dict()) + state_dict_numel(self.ddpg.actor.state_dict())
        ) * (bits / 8.0)

    def step_env(self, v: int, r: int):
        env = self.envs[v]
        if env.t >= self.episode_horizon:
            env.reset(seed=int(self.rng.integers(0, 2**31 - 1)))
            self.pending[v] = None
        x_sched, traj, s_stop, mask_stop = self.dqn.build_schedule(env, explore=True, round_idx=r)
        s_ddpg = env.ddpg_state(x_sched)
        if self.pending[v] is not None:
            ps, pa, pr = self.pending[v]
            self.ddpg.buffer.push(ps, pa, pr, s_ddpg)
        a_raw = self.ddpg.select_action(s_ddpg, explore=True)
        m = env.execute(x_sched, a_raw)
        self.pending[v] = (s_ddpg, a_raw.astype(np.float32), float(m["r_ddpg"]))
        x_empty = np.zeros_like(x_sched)
        self.dqn.store_schedule(
            traj, s_stop, mask_stop, env.stop_action, float(m["r_dqn"]),
            env.dqn_state(x_empty, 1.0), env.dqn_action_mask(x_empty, 1.0),
        )
        return m

    def run(self) -> dict:
        t0 = time.perf_counter()
        tcfg = self.cfg["training"]
        R = tcfg["rounds"]
        E = tcfg["env_steps_per_update"] * self.cfg["federated"]["local_updates_E"]
        steps_per_round = E * self.K
        eval_every = tcfg["eval_every_rounds"]
        total_steps = 0
        history = []
        dqn_sd = {k: v.detach().cpu().clone() for k, v in self.dqn.online.state_dict().items()}
        actor_sd = {k: v.detach().cpu().clone() for k, v in self.ddpg.actor.state_dict().items()}

        for r in range(R):
            utils = []
            for e in range(steps_per_round):
                v = e % self.K
                m = self.step_env(v, r)
                utils.append(m["utility"])
                total_steps += 1
                self.dqn.update()
                self.ddpg.update()

            entry = {"round": r, "train_utility": float(np.mean(utils)), "aggregated": (r + 1) % eval_every == 0}
            if (r + 1) % eval_every == 0 or r == R - 1:
                dqn_sd = {k: v.detach().cpu().clone() for k, v in self.dqn.online.state_dict().items()}
                actor_sd = {k: v.detach().cpu().clone() for k, v in self.ddpg.actor.state_dict().items()}
                val = evaluate_global(
                    self.cfg, self.n_urllc, self.n_embb, self.mode, self.calibration, self.weights,
                    dqn_sd, actor_sd, seed_base=self.seed + 50000,
                    n_episodes=tcfg["val_episodes"], steps_per_episode=tcfg["steps_per_episode"],
                )
                entry.update({f"val_{k}": v for k, v in val.items()})
            history.append(entry)

        train_time = time.perf_counter() - t0
        test_metrics = evaluate_global(
            self.cfg, self.n_urllc, self.n_embb, self.mode, self.calibration, self.weights,
            dqn_sd, actor_sd, seed_base=self.seed + 90000,
            n_episodes=tcfg["test_episodes"], steps_per_episode=tcfg["steps_per_episode"],
        )
        # Full trajectory sharing every step + global model broadcast every round to all K vehicles
        ul_bytes = total_steps * self.traj_bytes_per_step
        dl_bytes = R * self.K * self.model_bytes
        test_metrics.update(
            {
                "total_ul_bytes": ul_bytes,
                "total_dl_bytes": dl_bytes,
                "total_comm_bytes": ul_bytes + dl_bytes,
                "n_aggregations": R,
                "train_time_s": train_time,
            }
        )
        return {"test_metrics": test_metrics, "history": history, "agg_log": [], "dqn_sd": dqn_sd, "actor_sd": actor_sd}
