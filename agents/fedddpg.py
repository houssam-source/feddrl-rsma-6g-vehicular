import copy

import numpy as np
import torch
import torch.nn.functional as F

from .networks import DDPGActor, DDPGCritic
from .replay_buffer import DDPGReplayBuffer


class FedDDPGAgent:
    def __init__(self, state_dim: int, act_dim: int, cfg: dict, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        dcfg = cfg["agents"]["ddpg"]
        hidden = cfg["agents"]["hidden_dims"]
        self.actor = DDPGActor(state_dim, act_dim, hidden)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_target.eval()
        self.critic = DDPGCritic(state_dim, act_dim, hidden)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_target.eval()
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=dcfg["actor_lr"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=dcfg["critic_lr"])
        self.buffer = DDPGReplayBuffer(state_dim, act_dim, dcfg["buffer_capacity"])
        self.gamma = dcfg["gamma"]
        self.tau = dcfg["target_tau"]
        self.batch_size = dcfg["batch_size"]
        self.noise_std = dcfg["exploration_noise"]

    def select_action(self, s: np.ndarray, explore: bool = True) -> np.ndarray:
        return self.actor.act(s, noise_std=self.noise_std if explore else 0.0, rng=self.rng)

    def update(self) -> tuple[float | None, float | None]:
        if self.buffer.size < self.batch_size:
            return None, None
        s, a, r, s_next = self.buffer.sample(self.batch_size, self.rng)
        self.critic.train()
        with torch.no_grad():
            a_next = self.actor_target(s_next)
            q_next = self.critic_target(s_next, a_next)
            y = r + self.gamma * q_next
        q_pred = self.critic(s, a)
        critic_loss = F.mse_loss(q_pred, y)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0)
        self.critic_opt.step()

        self.actor.train()
        actor_loss = -self.critic(s, self.actor(s)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
        self.actor_opt.step()

        self.soft_update()
        return float(critic_loss.item()), float(actor_loss.item())

    def soft_update(self):
        with torch.no_grad():
            for p_t, p_o in zip(self.actor_target.parameters(), self.actor.parameters()):
                p_t.mul_(1.0 - self.tau).add_(p_o, alpha=self.tau)
            for p_t, p_o in zip(self.critic_target.parameters(), self.critic.parameters()):
                p_t.mul_(1.0 - self.tau).add_(p_o, alpha=self.tau)
