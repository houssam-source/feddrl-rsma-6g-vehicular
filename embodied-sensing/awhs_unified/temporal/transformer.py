"""Block 2: causal Temporal Transformer over window [t-L+1 .. t] -> H_t.

Strict causality: src mask allows token s to attend only to <= s. AoI enters
as a CONTINUOUS positional encoding (step index * W1 + aoi * W2), plus learned
agent-identity and line-identity embeddings. Output per step: H_t, a volatility
metric (||H_t - H_{t-1}||) and a next-step embedding prediction used by the
replay detector (temporal consistency).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class TemporalEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 64, heads: int = 4,
                 layers: int = 2, window: int = 8, n_agents: int = 256,
                 n_lines: int = 32):
        super().__init__()
        self.window = window
        self.inp = nn.Linear(in_dim, d_model)
        self.step_w = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.aoi_w = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.agent = nn.Embedding(n_agents + 1, d_model)
        self.line = nn.Embedding(n_lines + 1, d_model)
        enc = nn.TransformerEncoderLayer(d_model, heads, d_model * 2,
                                         batch_first=True, dropout=0.1,
                                         norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.next_head = nn.Linear(d_model, d_model)
        self.state_head = nn.Linear(d_model, 3)   # supervised link-state logits
        self.d_model = d_model

    def forward(self, x, aoi, slot_idx, agent_id, line_id, return_all=False):
        """x (B,T,in_dim), aoi (B,T) seconds, slot_idx (B,T) floats,
        ids (B,) ints. Returns (H_t, vol, pred_next, hidden_all)."""
        b, t, _ = x.shape
        causal = torch.triu(torch.full((t, t), float("-inf")), diagonal=1)
        h = (self.inp(x)
             + slot_idx.unsqueeze(-1) * self.step_w
             + aoi.unsqueeze(-1) * self.aoi_w
             + self.agent(agent_id).unsqueeze(1)
             + self.line(line_id).unsqueeze(1))
        hid = self.enc(h, mask=causal)
        last = hid[:, -1]
        vol = (hid[:, -1] - hid[:, -2]).norm(dim=-1) if t > 1 else \
            torch.zeros(b, device=x.device)
        pred = self.next_head(last)
        return last, vol, pred, (hid if return_all else None)


def make_windows(seq: list, L: int):
    """sliding windows over per-node feature stream (left-padded with zeros)."""
    out = []
    for i in range(len(seq)):
        win = seq[max(0, i - L + 1): i + 1]
        pad = [(np.zeros_like(seq[0]), 0.0, float(j) - len(win))
               for j in range(L - len(win))]
        out.append(pad + [(s, a, float(k)) for k, (s, a) in
                          enumerate(win, start=L - len(win))])
    return out


@torch.no_grad()
def encode_stream(model, feats: np.ndarray, aois: np.ndarray,
                  agent_id: int, line_id: int, device="cpu"):
    """feats (T, in_dim) -> H (T, d_model), vol (T,), pred_next (T, d_model)."""
    model.eval()
    T = len(feats)
    L = model.window
    x = np.stack([feats[max(0, t - L + 1): t + 1] if t >= L - 1 else
                  np.pad(feats[: t + 1], ((L - t - 1, 0), (0, 0)))
                  for t in range(T)])
    a = np.stack([aois[max(0, t - L + 1): t + 1] if t >= L - 1 else
                  np.pad(aois[: t + 1], (L - t - 1, 0)) for t in range(T)])
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)[None]
    at = torch.as_tensor(a, dtype=torch.float32, device=device)[None]
    st = torch.arange(T, dtype=torch.float32, device=device)[None]
    ids = torch.tensor([agent_id], device=device)
    last, vol, pred, _ = model(xt, at, st, ids, ids * 0 + line_id)
    return last[0].cpu().numpy(), vol[0].cpu().numpy(), pred[0].cpu().numpy()
