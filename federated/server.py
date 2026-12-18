import time

import numpy as np

from agents.feddqn import FedDQNAgent
from agents.fedddpg import FedDDPGAgent
from agents.meta_dqn import MetaDQN
from .aggregation import state_dict_numel, weighted_fedavg
from .client import FederatedClient
from .evaluate import evaluate_global
from .sketches import ParameterSketcher, compute_meta_state


class FederatedServer:
    def __init__(
        self,
        cfg: dict,
        n_urllc: int,
        n_embb: int,
        mode: str,
        calibration,
        weights,
        seed: int,
        fixed_tau: int | None = None,
        full_model_fl: bool = False,
    ):
        self.cfg = cfg
        self.K = n_urllc + n_embb
        self.n_urllc = n_urllc
        self.n_embb = n_embb
        self.mode = mode
        self.calibration = calibration
        self.weights = np.asarray(weights, dtype=np.float64)
        self.seed = seed
        self.fixed_tau = fixed_tau
        self.full_model_fl = full_model_fl
        self.rng = np.random.default_rng(seed + 777)

        template_env = FederatedClient(
            0, cfg, n_urllc, n_embb, mode, calibration, weights, seed, None, None, full_model_fl
        )
        self.state_dim_dqn = template_env.env.dqn_state_dim
        self.state_dim_ddpg = template_env.env.ddpg_state_dim
        self.n_actions_dqn = template_env.env.max_dqn_actions
        self.act_dim = template_env.env.act_dim

        self.global_dqn = FedDQNAgent(self.state_dim_dqn, self.n_actions_dqn, cfg, self.rng)
        self.global_ddpg = FedDDPGAgent(self.state_dim_ddpg, self.act_dim, cfg, self.rng)
        self.meta_dqn = MetaDQN(cfg, self.rng)

        self.dqn_numel = state_dict_numel(self.global_dqn.online.state_dict())
        self.actor_numel = state_dict_numel(self.global_ddpg.actor.state_dict())
        self.critic_numel = state_dict_numel(self.global_ddpg.critic.state_dict())
        bits = cfg["federated"]["bits_per_param"]
        self.full_model_bits = (self.dqn_numel + self.actor_numel + (self.critic_numel if full_model_fl else 0)) * bits

        fcfg = cfg["federated"]
        d_a = int(fcfg["sketch_dim"] * fcfg["sketch_actor_share"])
        d_d = fcfg["sketch_dim"] - d_a
        self.sketcher_actor = ParameterSketcher(self.actor_numel, d_a, seed + 1234)
        self.sketcher_dqn = ParameterSketcher(self.dqn_numel, d_d, seed + 5678)

        self.clients = [
            FederatedClient(
                v, cfg, n_urllc, n_embb, mode, calibration, weights, seed,
                self.sketcher_actor, self.sketcher_dqn, full_model_fl,
            )
            for v in range(self.K)
        ]

        mcfg = cfg["agents"]["meta_dqn"]
        self.ul_budget_bits = cfg["federated"]["ul_budget_mbits"] * 1e6
        self.dl_budget_bits = cfg["federated"]["dl_budget_mbits"] * 1e6

        self.tau = fixed_tau if fixed_tau is not None else mcfg["initial_tau"]
        self.rounds_since_agg = 0
        self.accum_sketch_bits = 0.0
        self.prev_channel_summary = None
        self.total_ul_bytes = 0.0
        self.total_dl_bytes = 0.0
        self.n_aggregations = 0
        self.history = []
        self.agg_log = []
        self.train_time_s = 0.0

    def global_state(self):
        dqn_sd = {k: v.detach().cpu().clone() for k, v in self.global_dqn.online.state_dict().items()}
        actor_sd = {k: v.detach().cpu().clone() for k, v in self.global_ddpg.actor.state_dict().items()}
        critic_sd = None
        if self.full_model_fl:
            critic_sd = {k: v.detach().cpu().clone() for k, v in self.global_ddpg.critic.state_dict().items()}
        return dqn_sd, actor_sd, critic_sd

    def validate(self, dqn_sd, actor_sd) -> dict:
        tcfg = self.cfg["training"]
        return evaluate_global(
            self.cfg, self.n_urllc, self.n_embb, self.mode, self.calibration, self.weights,
            dqn_sd, actor_sd, seed_base=self.seed + 50000,
            n_episodes=tcfg["val_episodes"], steps_per_episode=tcfg["steps_per_episode"],
        )

    def run(self, verbose: bool = False) -> dict:
        t_start = time.perf_counter()
        cfg = self.cfg
        tcfg = cfg["training"]
        fcfg = cfg["federated"]
        mcfg = cfg["agents"]["meta_dqn"]
        R = tcfg["rounds"]
        E = fcfg["local_updates_E"]
        eval_every = tcfg["eval_every_rounds"]

        dqn_sd, actor_sd, critic_sd = self.global_state()
        init_val = self.validate(dqn_sd, actor_sd)
        j_val_prev = init_val["utility"]
        for c in self.clients:
            c.sync_from_global(dqn_sd, actor_sd, critic_sd)

        s_m_prev = None
        a_m_prev = None
        pending_agg_reward_ctx = None

        for r in range(R):
            n_select = max(1, int(np.ceil(fcfg["client_fraction"] * self.K)))
            selected = self.rng.choice(self.K, size=n_select, replace=False)
            is_agg = self.rounds_since_agg + 1 >= self.tau

            pkgs = [self.clients[v].train_round(r, E, collect_models=is_agg) for v in selected]

            sk_bits = n_select * (fcfg["sketch_dim"] + fcfg["summary_dim"]) * fcfg["sketch_bits_per_scalar"]
            self.accum_sketch_bits += sk_bits
            self.total_ul_bytes += sk_bits / 8.0

            mean_summary = np.mean([p["summary"] for p in pkgs], axis=0)
            if self.prev_channel_summary is None:
                chi = 0.0
            else:
                chi = float(np.linalg.norm(mean_summary - self.prev_channel_summary) / (np.linalg.norm(self.prev_channel_summary) + 1e-12))
            self.prev_channel_summary = mean_summary

            g_dqn_flat = np.concatenate([p.detach().cpu().numpy().ravel() for p in self.global_dqn.online.parameters()])
            g_actor_flat = np.concatenate([p.detach().cpu().numpy().ravel() for p in self.global_ddpg.actor.parameters()])
            d_theta = self.sketcher_actor.drift([p["sk_actor"] for p in pkgs], g_actor_flat)
            d_psi = self.sketcher_dqn.drift([p["sk_dqn"] for p in pkgs], g_dqn_flat)

            bg_ul = self.rng.uniform(mcfg["background_ul_util_min"], mcfg["background_ul_util_max"])
            sk_util = self.accum_sketch_bits / self.ul_budget_bits
            rho_ul = float(np.clip(bg_ul + sk_util, 0.0, 1.0))

            s_m = compute_meta_state(d_theta, d_psi, chi, rho_ul, self.tau, cfg)
            self.rounds_since_agg += 1

            train_util = float(np.mean([p["train_utility"] for p in pkgs]))
            log_entry = {
                "round": r,
                "train_utility": train_util,
                "train_SE": float(np.mean([p["train_SE"] for p in pkgs])),
                "train_EE": float(np.mean([p["train_EE"] for p in pkgs])),
                "train_aoi": float(np.mean([p["train_aoi"] for p in pkgs])),
                "tau": self.tau,
                "aggregated": False,
                "drift_theta": d_theta,
                "drift_psi": d_psi,
                "env_drift": chi,
                "rho_ul": rho_ul,
                "cum_ul_bytes": self.total_ul_bytes,
                "cum_dl_bytes": self.total_dl_bytes,
            }

            if (r + 1) % eval_every == 0 and not is_agg:
                val = self.validate(dqn_sd, actor_sd)
                log_entry.update({f"val_{k}": v for k, v in val.items()})

            if is_agg:
                dqn_agg = weighted_fedavg([p["dqn_sd"] for p in pkgs], [p["n_dqn"] for p in pkgs])
                actor_agg = weighted_fedavg([p["actor_sd"] for p in pkgs], [p["n_ddpg"] for p in pkgs])
                self.global_dqn.online.load_state_dict(dqn_agg)
                self.global_dqn.target.load_state_dict(dqn_agg)
                self.global_ddpg.actor.load_state_dict(actor_agg)
                self.global_ddpg.actor_target.load_state_dict(actor_agg)
                critic_agg = None
                if self.full_model_fl:
                    critic_agg = weighted_fedavg([p["critic_sd"] for p in pkgs], [p["n_ddpg"] for p in pkgs])
                    self.global_ddpg.critic.load_state_dict(critic_agg)
                    self.global_ddpg.critic_target.load_state_dict(critic_agg)

                c_ul = n_select * self.full_model_bits
                n_dl = self.K if fcfg["downlink_broadcast_all"] else n_select
                c_dl = n_dl * self.full_model_bits
                self.total_ul_bytes += c_ul / 8.0
                self.total_dl_bytes += c_dl / 8.0
                self.n_aggregations += 1

                for c in self.clients:
                    c.sync_from_global(dqn_agg, actor_agg, critic_agg)
                dqn_sd, actor_sd, critic_sd = self.global_state()

                val = self.validate(dqn_sd, actor_sd)
                j_val = val["utility"]
                ul_term = (self.accum_sketch_bits + c_ul) / self.ul_budget_bits
                dl_term = c_dl / self.dl_budget_bits
                r_m = (
                    (j_val - j_val_prev)
                    - mcfg["lambda_ul"] * ul_term
                    - mcfg["lambda_dl"] * dl_term
                )

                if self.fixed_tau is None:
                    if s_m_prev is not None and a_m_prev is not None:
                        self.meta_dqn.buffer.push(s_m_prev, a_m_prev, float(r_m), s_m, np.ones(self.meta_dqn.n_actions, dtype=bool))
                        self.meta_dqn.update()
                    a_m_next = self.meta_dqn.select_action(s_m, r, explore=True)
                    next_tau = self.meta_dqn.actions[a_m_next]
                    s_m_prev, a_m_prev = s_m, a_m_next
                else:
                    next_tau = self.fixed_tau

                log_entry.update({f"val_{k}": v for k, v in val.items()})
                log_entry.update(
                    {
                        "aggregated": True,
                        "n_aggregations": self.n_aggregations,
                        "meta_reward": float(r_m),
                        "ul_term": float(ul_term),
                        "dl_term": float(dl_term),
                        "next_tau": next_tau,
                    }
                )
                self.agg_log.append(
                    {
                        "round": r,
                        "tau": self.tau,
                        "next_tau": next_tau,
                        "j_val": j_val,
                        "delta_j": j_val - j_val_prev,
                        "r_m": float(r_m),
                        "d_theta": d_theta,
                        "d_psi": d_psi,
                        "chi": chi,
                        "ul_mb": (self.accum_sketch_bits + c_ul) / 8e6,
                        "dl_mb": c_dl / 8e6,
                    }
                )
                j_val_prev = j_val
                self.tau = next_tau
                self.rounds_since_agg = 0
                self.accum_sketch_bits = 0.0

            self.history.append(log_entry)
            if verbose and (r % 10 == 0 or is_agg):
                v_util = log_entry.get("val_utility", float("nan"))
                print(f"[r={r:3d}] tau={log_entry['tau']:2d} agg={int(is_agg)} train_u={train_util:.4f} val_u={v_util:.4f}")

        self.train_time_s = time.perf_counter() - t_start
        dqn_sd, actor_sd, _ = self.global_state()
        test_metrics = evaluate_global(
            cfg, self.n_urllc, self.n_embb, self.mode, self.calibration, self.weights,
            dqn_sd, actor_sd, seed_base=self.seed + 90000,
            n_episodes=tcfg["test_episodes"], steps_per_episode=tcfg["steps_per_episode"],
        )
        test_metrics.update(
            {
                "total_ul_bytes": self.total_ul_bytes,
                "total_dl_bytes": self.total_dl_bytes,
                "total_comm_bytes": self.total_ul_bytes + self.total_dl_bytes,
                "n_aggregations": self.n_aggregations,
                "train_time_s": self.train_time_s,
                "final_tau": self.tau,
            }
        )
        return {
            "test_metrics": test_metrics,
            "history": self.history,
            "agg_log": self.agg_log,
            "dqn_sd": dqn_sd,
            "actor_sd": actor_sd,
            "meta_dqn_sd": {k: v.detach().cpu().clone() for k, v in self.meta_dqn.online.state_dict().items()},
        }
