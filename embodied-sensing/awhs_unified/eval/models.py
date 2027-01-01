"""Trainable model wrappers + leakage-free preparation for the closed loop.

Split rule (brief Sec. 0): episodes are partitioned by (SEED, SCENARIO) BEFORE
any fitting — PCA, temperature, CNN/ViT, temporal transformer all see train
episodes only. Saves artifacts under results/unified/ for the provenance log.

Wrappers expose the CPU inference API the engine needs:
  VisionModel.probs(frames B,1,32,32 -> B,3)   (temperature-calibrated)
  TemporalModel.predict(buf B,L,24, aoi B,L -> B,3)
  _raw variants return UNcalibrated outputs for the A4 ablation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from awhs_unified.confidence.calibration import (apply_temperature,
                                                temperature_scale)
from awhs_unified.features.visual_encoder import make_encoder, train
from awhs_unified.inputs.twin_multimodal import HYP, TwinWorld
from awhs_unified.temporal.transformer import TemporalEncoder

IN_DIM = 24  # 3 visual probs + 12 rf + 9 telemetry (telemetry 8 used +1 pad)


def _train_world(seed, rounds=6, n=256):
    cfg_stub = {"fusion": {}}
    w = TwinWorld(cfg_stub, np.random.default_rng(seed), n=n,
                  n_waves=3, scatter_prob=0.06)
    return w


def collect_vision_data(seeds, per_round=256, rounds=6):
    xs, ys = [], []
    for s in seeds:
        w = _train_world(s)
        rng = np.random.default_rng(1000 + s)
        k = min(per_round, w.n)
        for _ in range(rounds):
            w.step(1.0)
            idx = rng.choice(w.n, k, replace=False)
            truth = w.truth(idx)
            frames, _ = w.observe(idx, rng)
            xs.append(frames)
            ys.append(np.array([HYP.index(t) for t in truth]))
    return np.concatenate(xs), np.concatenate(ys).astype(np.int64)


class VisionModel:
    def __init__(self, enc, T=1.0, kind="cnn", dim=32):
        self.enc, self.T, self.kind = enc.eval(), float(T), kind

    def logits(self, frames):
        with torch.no_grad():
            x = torch.as_tensor(np.ascontiguousarray(frames),
                                dtype=torch.float32)
            _, l = self.enc(x)
        return l.numpy()

    def probs(self, frames, calibrated=True):
        lg = self.logits(frames)
        p = apply_temperature(lg, self.T if calibrated else 1.0)
        return p

    def save(self, path):
        torch.save({"state": self.enc.state_dict(), "T": self.T,
                    "kind": self.kind}, path)

    @classmethod
    def load(cls, path, dim=32):
        d = torch.load(path, map_location="cpu", weights_only=False)
        enc = make_encoder(d["kind"], dim)
        enc.load_state_dict(d["state"])
        return cls(enc, d["T"], d["kind"])


class TemporalModel:
    def __init__(self, net: TemporalEncoder, T=1.0):
        self.net, self.T = net.eval(), float(T)

    def predict(self, buf, aoi):
        with torch.no_grad():
            x = torch.as_tensor(np.ascontiguousarray(buf), dtype=torch.float32)
            a = torch.as_tensor(np.ascontiguousarray(aoi), dtype=torch.float32)
            B, L, _ = x.shape
            st = torch.arange(L, dtype=torch.float32).expand(B, -1)
            ids = torch.zeros(B, dtype=torch.long)
            last, _, _, _ = self.net(x, a, st, ids, ids)
            lg = self.net.state_head(last)
        return apply_temperature(lg.numpy(), self.T)

    def save(self, path):
        torch.save({"state": self.net.state_dict(), "T": self.T}, path)

    @classmethod
    def load(cls, path, in_dim=IN_DIM, d_model=64, heads=4, layers=2,
             window=8):
        net = TemporalEncoder(in_dim, d_model, heads, layers, window)
        d = torch.load(path, map_location="cpu", weights_only=False)
        net.load_state_dict(d["state"])
        return cls(net, d.get("T", 1.0))


def train_vision(cfg, out_dir, seeds_train, smoke=False, log=print):
    t0 = time.perf_counter()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    dim = int(cfg["features"]["embedding_dim"])
    kind = cfg["features"]["encoder"]
    x, y = collect_vision_data(seeds_train, rounds=3 if smoke else 8,
                               per_round=128 if smoke else 256)
    g = np.random.default_rng(99)
    perm = g.permutation(len(x))
    n_val = max(len(x) // 5, 64)
    tr, va = perm[:-n_val], perm[-n_val:]
    enc = make_encoder(kind, dim)
    fit = train(enc, x[tr], y[tr], epochs=4 if smoke else 15, seed=7)
    # temperature on VAL split only
    lgv = enc(torch.as_tensor(x[va], dtype=torch.float32))[1].detach().numpy()
    T = temperature_scale(lgv, y[va])
    model = VisionModel(enc, T, kind, dim)
    model.save(str(Path(out_dir) / "vision.pt"))
    acc = float((lgv.argmax(1) == y[va]).mean())
    log(f"[vision] val acc={acc:.3f} T={T:.3f} ({time.perf_counter()-t0:.1f}s)")
    return {"val_acc": acc, "temperature": T, "fit": fit,
            "wall_s": time.perf_counter() - t0}


def _rf_tel_vecs(w, idx, rng, pl_n=2.4):
    from awhs_unified.features.rf_processor import pl_model_db, rf_features
    from awhs_unified.features.telemetry_encoder import telemetry_features
    d = np.maximum(np.linalg.norm(w.pos[idx] - w.bs, axis=1), 1.0)
    sh = np.array([w.shadow(w.pos[i]) for i in idx])
    rsrp = 10.0 - (61.0 + 10 * pl_n * np.log10(d)) - sh + rng.normal(0, 2.5, len(idx))
    snr = rsrp + 94.0
    out = []
    for k, i in enumerate(idx):
        rf = type("R", (), {"rsrp_dbm": np.array([rsrp[k]]),
                            "snr_db": np.array([snr[k]]), "h_est": None,
                            "t_gen": w.t})()
        tel = type("T", (), {"pos": w.pos[i], "vel": w.vel[i], "battery": 0.8,
                             "link_q": float(np.clip(1 - sh[k] / 40, 0.05, 1)),
                             "t_gen": w.t})()
        f_rf = rf_features(rf, float(d[k]),
                           float(pl_model_db(float(d[k]), pl_n)))
        f_tel = telemetry_features(tel)
        out.append(np.concatenate([f_rf, f_tel[:8], [0.0]]))
    return np.asarray(out), sh


def collect_temporal_data(vision: VisionModel, seeds, L=8, rounds=6,
                          per_node_stride=1, smoke=False):
    """Sequences of blended feature vectors labeled with per-node truth."""
    X, A, Y = [], [], []
    n_seq = 600 if smoke else 1800
    for s in seeds:
        w = _train_world(s)
        rng = np.random.default_rng(2000 + s)
        hist_v, hist_a = {}, {}
        got = 0
        r = 0
        while got < n_seq // max(len(seeds), 1) and r < 60:
            w.step(1.0)
            r += 1
            idx = rng.choice(w.n, 96 if smoke else 200, replace=False)
            frames, _ = w.observe(idx, rng)
            vp = vision.probs(frames)
            ftv, _ = _rf_tel_vecs(w, idx, rng)
            for k, i in enumerate(idx):
                i = int(i)
                v = np.concatenate([vp[k], ftv[k]])
                a = float(rng.exponential(0.5) + 0.1)
                hv = hist_v.setdefault(i, np.zeros((L, IN_DIM)))
                ha = hist_a.setdefault(i, np.zeros(L))
                hist_v[i] = np.roll(hv, -1, axis=0)
                hist_v[i, -1] = v
                hist_a[i] = np.roll(ha, -1)
                hist_a[i, -1] = a
                if r >= L:
                    X.append(hist_v[i].copy())
                    A.append(hist_a[i].copy())
                    Y.append(HYP.index(str(w.truth(np.array([i]))[0])))
                    got += 1
                    if got >= n_seq // max(len(seeds), 1):
                        break
    return np.asarray(X), np.asarray(A), np.asarray(Y, dtype=np.int64)


def train_temporal(cfg, vision: VisionModel, out_dir, seeds_train,
                   seeds_val, smoke=False, log=print):
    t0 = time.perf_counter()
    tc = cfg["temporal"]
    net = TemporalEncoder(IN_DIM, int(tc["d_model"]), int(tc["n_heads"]),
                          int(tc["n_layers"]), int(tc["window_L"]))
    xtr, atr, ytr = collect_temporal_data(vision, seeds_train,
                                          int(tc["window_L"]), smoke=smoke)
    xva, ava, yva = collect_temporal_data(vision, seeds_val,
                                          int(tc["window_L"]), smoke=smoke)
    # split val sequences: first half fits temperature, second audits acc
    half = max(len(xva) // 2, 8)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    ce = torch.nn.CrossEntropyLoss()
    xt, at, yt = (torch.as_tensor(xtr, dtype=torch.float32),
                  torch.as_tensor(atr, dtype=torch.float32),
                  torch.as_tensor(ytr))
    bs = 96 if smoke else 128
    epochs = 4 if smoke else 25
    curve = []
    for ep in range(epochs):
        perm = torch.randperm(len(xt), generator=torch.Generator().manual_seed(ep))
        tot = 0.0
        for k in range(0, len(perm), bs):
            sl = perm[k:k + bs]
            opt.zero_grad()
            causal = torch.triu(torch.full((xt.shape[1], xt.shape[1]),
                                           float("-inf")), diagonal=1)
            hid = _enc_forward(net, xt[sl], at[sl], causal)
            loss = ce(net.state_head(hid[:, -1]), yt[sl])
            loss.backward()
            opt.step()
            tot += float(loss) * len(sl)
        with torch.no_grad():
            hv = _enc_forward(net, torch.as_tensor(xva[:half], dtype=torch.float32),
                              torch.as_tensor(ava[:half], dtype=torch.float32),
                              torch.triu(torch.full((xt.shape[1], xt.shape[1]),
                                                    float("-inf")), diagonal=1))
            lg_val = net.state_head(hv[:, -1]).numpy()
        T = temperature_scale(lg_val, yva[:half])
        curve.append({"epoch": ep, "loss": tot / len(xt), "T": T})
    with torch.no_grad():
        hv = _enc_forward(net, torch.as_tensor(xva[half:], dtype=torch.float32),
                          torch.as_tensor(ava[half:], dtype=torch.float32),
                          torch.triu(torch.full((xt.shape[1], xt.shape[1]),
                                                float("-inf")), diagonal=1))
        lg = net.state_head(hv[:, -1]).numpy()
    acc = float((apply_temperature(lg, T).argmax(1) == yva[half:]).mean())
    model = TemporalModel(net, T)
    model.save(str(Path(out_dir) / "temporal.pt"))
    log(f"[temporal] val acc={acc:.3f} T={T:.3f} "
        f"({time.perf_counter()-t0:.1f}s)")
    return {"val_acc": acc, "temperature": T, "curve": curve,
            "wall_s": time.perf_counter() - t0}


def _enc_forward(net, x, a, causal):
    B, L, _ = x.shape
    st = torch.arange(L, dtype=torch.float32).expand(B, -1)
    ids = torch.zeros(B, dtype=torch.long)
    h = (net.inp(x) + st.unsqueeze(-1) * net.step_w
         + a.unsqueeze(-1) * net.aoi_w
         + net.agent(ids).unsqueeze(1) + net.line(ids).unsqueeze(1))
    return net.enc(h, mask=causal)
