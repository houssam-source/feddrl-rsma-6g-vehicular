import copy

import numpy as np
import torch
import torch.nn.functional as F

from .networks import MaskedQNetwork
from .replay_buffer import DQNReplayBuffer


class MetaDQN:
    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        mcfg = cfg["agents"]["meta_dqn"]
        self.actions = list(mcfg["actions"])
        self.n_actions = len(self.actions)
        self.online = MaskedQNetwork(5, self.n_actions, mcfg["hidden_dims"])
        self.target = copy.deepcopy(self.online)
        self.target.eval()
        self.opt = torch.optim.Adam(self.online.parameters(), lr=mcfg["lr"])
        self.buffer = DQNReplayBuffer(5, self.n_actions, mcfg["buffer_capacity"])
        self.gamma = mcfg["gamma"]
        self.tau = mcfg["target_tau"]
        self.batch_size = mcfg["batch_size"]
        self.eps_start = mcfg["eps_start"]
        self.eps_end = mcfg["eps_end"]
        self.eps_decay_rounds = mcfg["eps_decay_rounds"]

    def epsilon(self, round_idx: int) -> float:
        frac = min(1.0, round_idx / max(1, self.eps_decay_rounds))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def select_action(self, s: np.ndarray, round_idx: int, explore: bool = True) -> int:
        eps = self.epsilon(round_idx) if explore else 0.0
        mask = np.ones(self.n_actions, dtype=bool)
        return self.online.act(s, mask, eps=eps, rng=self.rng)

    def update(self) -> float | None:
        if self.buffer.size < self.batch_size:
            return None
        s, a, r, s_next, m_next = self.buffer.sample(self.batch_size, self.rng)
        with torch.no_grad():
            q_next = self.target(s_next).masked_fill(~m_next, -1e9)
            y = r + self.gamma * q_next.max(dim=1).values
        q_sa = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = F.mse_loss(q_sa, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            for p_t, p_o in zip(self.target.parameters(), self.online.parameters()):
                p_t.mul_(1.0 - self.tau).add_(p_o, alpha=self.tau)
        return float(loss.item())
