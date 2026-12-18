import numpy as np
import torch
import torch.nn as nn


def build_mlp(in_dim: int, hidden_dims: list[int], out_dim: int) -> nn.Sequential:
    layers = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class MaskedQNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden_dims: list[int]):
        super().__init__()
        self.net = build_mlp(state_dim, hidden_dims, n_actions)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)

    @torch.no_grad()
    def act(self, s: np.ndarray, mask: np.ndarray, eps: float = 0.0, rng: np.random.Generator | None = None) -> int:
        valid = np.flatnonzero(mask)
        if valid.size == 0:
            return int(np.flatnonzero(mask)[0]) if np.any(mask) else 0
        if eps > 0.0 and rng is not None and rng.random() < eps:
            return int(rng.choice(valid))
        self.eval()
        st = torch.from_numpy(np.asarray(s, dtype=np.float32)).unsqueeze(0)
        mt = torch.from_numpy(mask).unsqueeze(0)
        q = self.forward(st).masked_fill(~mt, -1e9)
        return int(torch.argmax(q, dim=1).item())


class DDPGActor(nn.Module):
    def __init__(self, state_dim: int, act_dim: int, hidden_dims: list[int]):
        super().__init__()
        self.net = build_mlp(state_dim, hidden_dims, act_dim)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(s))

    @torch.no_grad()
    def act(self, s: np.ndarray, noise_std: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
        self.eval()
        st = torch.from_numpy(np.asarray(s, dtype=np.float32)).unsqueeze(0)
        a = self.forward(st).squeeze(0).cpu().numpy()
        if noise_std > 0.0 and rng is not None:
            a = a + rng.normal(0.0, noise_std, size=a.shape)
        return np.clip(a, -1.0, 1.0).astype(np.float64)


class DDPGCritic(nn.Module):
    def __init__(self, state_dim: int, act_dim: int, hidden_dims: list[int]):
        super().__init__()
        self.net = build_mlp(state_dim + act_dim, hidden_dims, 1)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s, a], dim=-1)).squeeze(-1)
