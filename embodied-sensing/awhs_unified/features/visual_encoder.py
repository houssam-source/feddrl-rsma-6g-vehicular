"""Block 1a: visual encoder — compact CNN and lightweight ViT (torch.nn
primitives only; torchvision unavailable offline). Emits 3-class link-state
logits + calibrated visual embeddings f_vis (embedding_dim).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    def __init__(self, dim: int = 32, n_cls: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.ReLU(),   # 16
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),  # 8
            nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.ReLU(), # 4
            nn.Flatten(),
        )
        self.head = nn.Linear(16 * 4 * 4, dim + n_cls)
        self.dim = dim

    def forward(self, x):
        h = self.head(self.conv(x))
        return h[:, : self.dim], h[:, self.dim:]


class TinyViT(nn.Module):
    def __init__(self, dim: int = 32, n_cls: int = 3, patch: int = 8,
                 depth: int = 2, heads: int = 4):
        super().__init__()
        self.patch = patch
        n_tok = (32 // patch) ** 2
        self.proj = nn.Conv2d(1, dim, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n_tok + 1, dim))
        enc = nn.TransformerEncoderLayer(dim, heads, dim * 2, batch_first=True,
                                         norm_first=True)
        self.enc = nn.TransformerEncoder(enc, depth)
        self.head = nn.Linear(dim, n_cls)
        self.dim = dim
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x):
        b = x.shape[0]
        t = self.proj(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(b, -1, -1), t], 1) + self.pos
        h = self.enc(t)[:, 0]
        return h, self.head(h)


def make_encoder(kind: str, dim: int = 32):
    if kind == "cnn":
        return SmallCNN(dim)
    if kind == "vit":
        return TinyViT(dim)
    raise ValueError(f"unknown encoder kind {kind}")


@torch.no_grad()
def encode(model, frames: np.ndarray, device="cpu", batch=256):
    """frames (T,1,H,W) float32 0..1 -> (emb (T,dim), probs (T,3))."""
    model.eval()
    embs, probs = [], []
    for s in range(0, len(frames), batch):
        x = torch.as_tensor(frames[s:s + batch], device=device)
        e, l = model(x)
        embs.append(e.cpu().numpy())
        probs.append(torch.softmax(l, -1).cpu().numpy())
    return np.concatenate(embs), np.concatenate(probs)


def train(model, x, y, epochs=15, lr=1e-3, batch=256, device="cpu", seed=0):
    """Teacher-labeled twin frames; returns fit dict (loss curve)."""
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    xt = torch.as_tensor(x, device=device)
    yt = torch.as_tensor(y, device=device, dtype=torch.long)
    ce = nn.CrossEntropyLoss()
    losses = []
    n = len(xt)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(device)
        tot = 0.0
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            opt.zero_grad()
            _, l = model(xt[idx])
            loss = ce(l, yt[idx])
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        losses.append(tot / n)
    return {"final_loss": losses[-1], "curve": losses}
