import copy

import numpy as np
import torch
import torch.nn.functional as F

from .networks import MaskedQNetwork
from .replay_buffer import DQNReplayBuffer


class FedDQNAgent:
    def __init__(self, state_dim: int, n_actions: int, cfg: dict, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        dcfg = cfg["agents"]["dqn"]
        hidden = cfg["agents"]["hidden_dims"]
        self.online = MaskedQNetwork(state_dim, n_actions, hidden)
        self.target = copy.deepcopy(self.online)
        self.target.eval()
        self.opt = torch.optim.Adam(self.online.parameters(), lr=dcfg["lr"])
        self.buffer = DQNReplayBuffer(state_dim, n_actions, dcfg["buffer_capacity"])
        self.gamma = dcfg["gamma"]
        self.tau = dcfg["target_tau"]
        self.batch_size = dcfg["batch_size"]
        self.eps_start = dcfg["eps_start"]
        self.eps_end = dcfg["eps_end"]
        self.eps_decay_rounds = dcfg["eps_decay_rounds"]
        self.max_sched_steps = dcfg["max_sched_steps"]

    def epsilon(self, round_idx: int) -> float:
        frac = min(1.0, round_idx / max(1, self.eps_decay_rounds))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def build_schedule(self, env, explore: bool = True, round_idx: int = 0):
        x = np.zeros((env.B, env.K), dtype=np.float64)
        p_rem = 1.0
        eps = self.epsilon(round_idx) if explore else 0.0
        traj = []
        for _m in range(self.max_sched_steps):
            mask = env.dqn_action_mask(x, p_rem)
            s_m = env.dqn_state(x, p_rem)
            if not np.any(mask[:-1]):
                break
            a = self.online.act(s_m, mask, eps=eps, rng=self.rng)
            if a == env.stop_action:
                break
            x_next, p_next, done = env.apply_dqn_action(x, p_rem, a)
            s_next = env.dqn_state(x_next, p_next)
            mask_next = env.dqn_action_mask(x_next, p_next)
            traj.append((s_m, a, 0.0, s_next, mask_next))
            x, p_rem = x_next, p_next
            if done:
                break
        s_stop = env.dqn_state(x, p_rem)
        mask_stop = env.dqn_action_mask(x, p_rem)
        return x, traj, s_stop, mask_stop

    def store_schedule(self, traj, s_stop, mask_stop, stop_action: int, r_dqn: float, s_next_slot: np.ndarray, mask_next_slot: np.ndarray):
        for (s_m, a, r, s_next, m_next) in traj:
            self.buffer.push(s_m, a, r, s_next, m_next)
        self.buffer.push(s_stop, stop_action, r_dqn, s_next_slot, mask_next_slot)

    def update(self) -> float | None:
        if self.buffer.size < self.batch_size:
            return None
        self.online.train()
        s, a, r, s_next, m_next = self.buffer.sample(self.batch_size, self.rng)
        with torch.no_grad():
            q_next = self.target(s_next).masked_fill(~m_next, -1e9)
            max_q = q_next.max(dim=1).values
            y = r + self.gamma * max_q
        q_sa = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = F.mse_loss(q_sa, y)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.opt.step()
        self.soft_update()
        return float(loss.item())

    def soft_update(self):
        with torch.no_grad():
            for p_t, p_o in zip(self.target.parameters(), self.online.parameters()):
                p_t.mul_(1.0 - self.tau).add_(p_o, alpha=self.tau)
