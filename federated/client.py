import numpy as np

from agents.feddqn import FedDQNAgent
from agents.fedddpg import FedDDPGAgent
from env.vehicular_env import VehicularRSMAEnv
from .aggregation import flat_to_module, module_to_flat


class FederatedClient:
    def __init__(
        self,
        client_id: int,
        cfg: dict,
        n_urllc: int,
        n_embb: int,
        mode: str,
        calibration,
        weights,
        seed: int,
        sketcher_actor,
        sketcher_dqn,
        full_model_fl: bool = False,
    ):
        self.client_id = client_id
        self.cfg = cfg
        self.full_model_fl = full_model_fl
        self.env = VehicularRSMAEnv(
            cfg, n_urllc=n_urllc, n_embb=n_embb, mode=mode, calibration=calibration, seed=seed + client_id * 131
        )
        self.env.set_weights(weights)
        self.rng = np.random.default_rng(seed + client_id * 977)
        self.dqn = FedDQNAgent(self.env.dqn_state_dim, self.env.max_dqn_actions, cfg, self.rng)
        self.ddpg = FedDDPGAgent(self.env.ddpg_state_dim, self.env.act_dim, cfg, self.rng)
        self.sketcher_actor = sketcher_actor
        self.sketcher_dqn = sketcher_dqn
        self.pending_ddpg = None
        self.episode_horizon = cfg["training"]["steps_per_episode"] * 2

    def sync_from_global(self, dqn_sd, actor_sd, critic_sd=None):
        self.dqn.online.load_state_dict(dqn_sd)
        self.dqn.target.load_state_dict(dqn_sd)
        self.ddpg.actor.load_state_dict(actor_sd)
        self.ddpg.actor_target.load_state_dict(actor_sd)
        if critic_sd is not None:
            self.ddpg.critic.load_state_dict(critic_sd)
            self.ddpg.critic_target.load_state_dict(critic_sd)

    def train_round(self, round_idx: int, n_steps: int, collect_models: bool = False) -> dict:
        if self.env.t >= self.episode_horizon:
            self.env.reset(seed=int(self.rng.integers(0, 2**31 - 1)))
            self.pending_ddpg = None

        dqn_pushes = 0
        ddpg_pushes = 0
        utils, ses, ees, aoIs = [], [], [], []
        for _ in range(n_steps):
            x_sched, traj, s_stop, mask_stop = self.dqn.build_schedule(self.env, explore=True, round_idx=round_idx)
            s_ddpg = self.env.ddpg_state(x_sched)
            if self.pending_ddpg is not None:
                ps, pa, pr = self.pending_ddpg
                self.ddpg.buffer.push(ps, pa, pr, s_ddpg)
                ddpg_pushes += 1
                self.pending_ddpg = None

            a_raw = self.ddpg.select_action(s_ddpg, explore=True)
            m = self.env.execute(x_sched, a_raw)
            self.pending_ddpg = (s_ddpg, a_raw.astype(np.float32), float(m["r_ddpg"]))

            x_empty = np.zeros_like(x_sched)
            s_next_slot = self.env.dqn_state(x_empty, 1.0)
            mask_next_slot = self.env.dqn_action_mask(x_empty, 1.0)
            self.dqn.store_schedule(
                traj, s_stop, mask_stop, self.env.stop_action, float(m["r_dqn"]), s_next_slot, mask_next_slot
            )
            dqn_pushes += len(traj) + 1

            self.dqn.update()
            self.ddpg.update()

            utils.append(m["utility"])
            ses.append(m["SE"])
            ees.append(m["EE"])
            aoIs.append(m["mean_aoi"])

        actor_flat = module_to_flat(self.ddpg.actor)
        dqn_flat = module_to_flat(self.dqn.online)
        pkg = {
            "client_id": self.client_id,
            "sk_actor": self.sketcher_actor.project(actor_flat),
            "sk_dqn": self.sketcher_dqn.project(dqn_flat),
            "summary": self.env.channel.summary_stats(),
            "n_dqn": dqn_pushes,
            "n_ddpg": max(ddpg_pushes, 1),
            "train_utility": float(np.mean(utils)),
            "train_SE": float(np.mean(ses)),
            "train_EE": float(np.mean(ees)),
            "train_aoi": float(np.mean(aoIs)),
        }
        if collect_models:
            pkg["dqn_sd"] = {k: v.detach().cpu().clone() for k, v in self.dqn.online.state_dict().items()}
            pkg["actor_sd"] = {k: v.detach().cpu().clone() for k, v in self.ddpg.actor.state_dict().items()}
            if self.full_model_fl:
                pkg["critic_sd"] = {k: v.detach().cpu().clone() for k, v in self.ddpg.critic.state_dict().items()}
            pkg["actor_flat"] = actor_flat
            pkg["dqn_flat"] = dqn_flat
        return pkg
