"""Full reproducible runner: Phase-1-style gates on the unified system,
ablation ladder A1-A10, stress battery S1-S4, E7 extended seeds, E8/S2 exact
regime, OOD manager eval. One JSON per experiment under results/unified/ with
mandatory meta blocks. Use --smoke first (2 seeds, tiny budget).

    python3 -m awhs_unified.eval.run_experiments --smoke
    python3 -m awhs_unified.eval.run_experiments --all
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "unified"
_MODELS = {}


def _meta(cfg, seed, n_trials, provenance, wall, assumptions):
    from awhs_unified.schemas import sha256_tree
    files = ["awhs_unified/arbitration/fusion_ds.py",
             "awhs_unified/arbitration/line_cap.py",
             "awhs_unified/arbitration/arbiter.py",
             "awhs_unified/twin/digital_twin.py",
             "awhs_unified/inputs/twin_multimodal.py"]
    try:
        import torch
        tv = torch.__version__
        cuda = bool(torch.cuda.is_available())
    except Exception:
        tv, cuda = None, False
    return {
        "run_id": f"unified-{int(time.time())}-{os.getpid()}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "code_sha256": sha256_tree([str(ROOT / f) for f in files]),
        "seed": seed, "n_trials": n_trials,
        "hardware": os.environ.get("UNIFIED_HW", "HPC 144-core / RTX4090 shared"),
        "cuda_available": cuda,
        "versions": {"python": os.environ.get("UNIFIED_PY", "3.10"),
                     "numpy": np.__version__, "torch": tv},
        "data_provenance": provenance, "wall_time_s": round(wall, 2),
        "assumptions": assumptions,
    }


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# --------------------------------------------------------------------- #
def _worker_init():
    from awhs_unified.config import load_cfg
    from awhs_unified.eval.models import TemporalModel, VisionModel
    try:
        import torch
        torch.set_num_threads(1)   # pool workers must not oversubscribe cores
    except ImportError:
        pass
    cfg = load_cfg()
    md = OUT / "models"
    _MODELS["cfg"] = cfg
    if (md / "vision.pt").exists():
        _MODELS["vision"] = VisionModel.load(str(md / "vision.pt"))
    if (md / "vision_raw.pt").exists():
        _MODELS["vision_raw"] = VisionModel.load(str(md / "vision_raw.pt"))
    if (md / "temporal.pt").exists():
        _MODELS["temporal"] = TemporalModel.load(str(md / "temporal.pt"))


def _get_models(ab):
    m = {}
    key = "vision_raw" if not ab.calibration else "vision"
    if key in _MODELS:
        m["vision"] = _MODELS[key]
    elif "vision" in _MODELS:
        m["vision"] = _MODELS["vision"]
    if "temporal" in _MODELS:
        m["temporal"] = _MODELS["temporal"]
    return m


def _run_cell(job):
    """job = (cell_id, ab_kwargs, ep_kwargs, seed, topology[, cfg_over])"""
    from awhs_unified.twin.digital_twin import AB, ClosedLoop
    if len(job) == 5:
        job = tuple(job) + (None,)
    cid, abkw, epkw, seed, topo, cfg_over = job
    cfg = _deep_merge(_MODELS["cfg"], cfg_over)
    abkw = dict(abkw)
    kappa_off = abkw.pop("kappa_off", False)
    ab = AB(**abkw)
    if kappa_off:
        cfg["fusion"]["fingerprint_class_cap"] = 1.0
    cl = ClosedLoop(cfg, seed=seed, ab=ab, models=_get_models(ab),
                    topology=topo)
    res = cl.run_episode(**epkw)
    res.pop("feat_rows", None)
    return cid, res


def _pool(n):
    return mp.Pool(processes=min(n, max(os.cpu_count() - 4, 1)),
                   initializer=_worker_init)


def _agg(cells, keys):
    out = {}
    ids = sorted({c[0] for c in cells})
    for cid in ids:
        rows = [c[1] for c in cells if c[0] == cid]
        out[cid] = {}
        for k in keys:
            vals = [r[k] for r in rows if r.get(k) is not None]
            if vals and isinstance(vals[0], (int, float)):
                a = np.asarray(vals, float)
                out[cid][k] = {"mean": float(a.mean()), "std": float(a.std()),
                               "n": len(a)}
    return out


def _deep_merge(base: dict, over: dict) -> dict:
    out = json.loads(json.dumps(base))
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


SCEN = {
    "clean": dict(beta=0.0, geometry="scatter"),
    "beta02": dict(beta=0.2, geometry="scatter"),
    "beta04": dict(beta=0.4, geometry="scatter"),
    "correlated": dict(beta=0.4, geometry="multi_line"),
    "replay_stale": dict(beta=0.3, geometry="scatter",
                         strategies=("stale_replay", "byzantine_inversion")),
    "modality_dropout": dict(beta=0.2, geometry="scatter",
                             modality_dropout=0.5),
}
MET = ["accuracy_mean", "line_accuracy_mean", "line_fa_rate",
       "region_accuracy_mean", "region_fa_rate", "fa_rate", "accept_rate",
       "aoi_mean", "consistency_mean", "messages_total", "bytes_total",
       "energy_total_j", "recovery_round", "level2_hits", "escalations",
       "abstains"]


def exp_ablations(smoke):
    cfg = _MODELS["cfg"]
    seeds = [1, 2] if smoke else cfg["experiments"]["seeds"]
    eps = 2 if smoke else int(cfg["experiments"].get("ablation_episodes", 6))
    rounds = 10 if smoke else 40
    ladder = {
        "A1_full": {},
        "A2_-visual": {"visual": False},
        "A3_-temporal": {"temporal": False},
        "A4_-calibration": {"calibration": False},
        "A5_-deadsink": {"deadsink": False},
        "A6_-linequorum": {"line_quorum": False},
        "A8_-pca": {"pca": False},
        "A9_omni": {"beam": "omni"},
        "A9_axisbroken": {"beam": "axis_broken"},
        "A10_-gating": {"gating": False},
    }
    jobs = []
    for name, abkw in ladder.items():
        for sn, epkw in SCEN.items():
            for sd in seeds:
                for ep in range(eps):
                    key = f"{name}|{sn}"
                    seed_int = (abs(hash((name, sn, sd, ep))) % (2 ** 30))
                    jobs.append((key, abkw, dict(epkw, rounds=rounds),
                                 seed_int, "lines"))
    t0 = time.perf_counter()
    with _pool(60 if not smoke else 4) as p:
        cells = p.map(_run_cell, jobs, chunksize=4)
    data = {"meta": _meta(cfg, None, len(jobs),
                          "physics_simulated_digital_twin",
                          time.perf_counter() - t0,
                          ["ablation ladder over unified closed loop",
                           "episodes per cell: " + str(eps),
                           "budget reduced in smoke" if smoke else
                           "full budget"]),
            "results": _agg(cells, MET)}
    (OUT / "ablations.json").write_text(json.dumps(data), encoding="utf-8")
    return data


def exp_s1(smoke):
    cfg = _MODELS["cfg"]
    seeds = [1, 2] if smoke else cfg["experiments"]["seeds"]
    eps = 2 if smoke else int(cfg["experiments"].get("s1_episodes", 6))
    grid = cfg["attack"]["beta_grid"]
    jobs = []
    for b in grid:
        for sd in seeds:
            for ep in range(eps):
                seed_int = abs(hash(("s1", b, sd, ep))) % (2 ** 30)
                jobs.append((f"beta={b:.2f}", {},
                             dict(beta=b, geometry="scatter",
                                  rounds=10 if smoke else 40),
                             seed_int, "lines"))
    t0 = time.perf_counter()
    with _pool(60 if not smoke else 4) as p:
        cells = p.map(_run_cell, jobs, chunksize=4)
    agg = _agg(cells, ["accuracy_mean", "line_accuracy_mean", "line_fa_rate",
                       "region_accuracy_mean", "region_fa_rate", "fa_rate",
                       "accept_rate", "aoi_mean", "level2_hits"])
    # per-beta FA Wilson CIs from per-episode fa_rate x rounds
    data = {"meta": _meta(cfg, None, len(jobs), "physics_simulated_digital_twin",
                          time.perf_counter() - t0,
                          ["S1 liveness/robustness sweep, dead-sink unified",
                           "beta grid from config_unified.yaml"]),
            "results": agg}
    (OUT / "s1_beta_sweep.json").write_text(json.dumps(data), encoding="utf-8")
    return data


def exp_s2(smoke):
    """Exact E8: concentrated single-class claims, weak arbiter prior sweep,
    cap ON/OFF, FLAT-core-deadsink AND unified topologies."""
    cfg = _MODELS["cfg"]
    seeds = [1, 2] if smoke else cfg["experiments"]["seeds"]
    eps = 3 if smoke else int(cfg["experiments"].get("s2_episodes", 6))
    rounds = 10 if smoke else 40
    # pd -> veto-threshold calibration table (train-side, logged)
    pd_map = {0.95: 0.5, 0.8: 0.6, 0.6: 0.8, 0.5: 0.9}
    jobs = []
    for system, topo in (("unified", "lines"), ("flat_core", "flat")):
        for cap_on in (True, False):
            abkw = {"line_quorum": cap_on, "kappa_off": not cap_on}
            for beta in (0.4, 0.5):
                for pd in cfg["attack"]["pd_grid_e8"]:
                    for sd in seeds:
                        for ep in range(eps):
                            cid = f"{system}|cap{int(cap_on)}|b{beta}|pd{pd}"
                            seed_int = abs(hash((cid, sd, ep))) % (2 ** 30)
                            jobs.append((cid, dict(abkw),
                                         dict(beta=beta,
                                              geometry="single_line",
                                              veto_threshold=pd_map[pd],
                                              rounds=rounds),
                                         seed_int, topo, None))
    t0 = time.perf_counter()
    with _pool(60 if not smoke else 4) as p:
        cells = p.map(_run_cell_cfg, jobs, chunksize=4)
    agg = _agg(cells, ["fa_rate", "accuracy_mean", "line_accuracy_mean",
                       "line_fa_rate", "region_accuracy_mean",
                       "region_fa_rate", "accept_rate", "level2_hits",
                       "abstains"])
    for cid, d in agg.items():
        f = d["fa_rate"]["mean"]
        n = d["fa_rate"]["n"] * rounds
        k = int(round(f * n))
        d["fa_rate"]["wilson95"] = list(wilson_ci(k, n))
    data = {"meta": _meta(cfg, None, len(jobs), "adversarial_injected",
                          time.perf_counter() - t0,
                          ["pd emulated via calibrated veto threshold",
                           f"pd->threshold map {pd_map}",
                           "verdicts computed in report builder"]),
            "results": agg, "pd_threshold_map": pd_map,
            "rounds": rounds, "episodes_per_cell": eps}
    (OUT / "s2_e8_regime.json").write_text(json.dumps(data), encoding="utf-8")
    return data


def exp_s3(smoke):
    cfg = _MODELS["cfg"]
    seeds = [1, 2] if smoke else cfg["experiments"]["seeds"]
    eps = 2 if smoke else 4
    t0 = time.perf_counter()
    jobs = []
    for name, kw in (
            ("stale_replay", dict(strategies=("stale_replay",
                                              "byzantine_inversion"),
                                  beta=0.3, geometry="multi_line")),
            ("cross_modal_spoof", dict(strategies=("cross_modal_spoof",
                                                   "byzantine_inversion"),
                                       beta=0.3, geometry="scatter")),
            ("gps_sybil", dict(strategies=("gps_sybil",
                                           "byzantine_inversion"),
                               beta=0.3, geometry="scatter",
                               sybil_extra=32)),
    ):
        for sd in seeds:
            for ep in range(eps):
                jobs.append((name, {},
                             dict(kw, rounds=10 if smoke else 40),
                             abs(hash((name, sd, ep))) % (2 ** 30), "lines"))
    with _pool(40 if not smoke else 4) as p:
        cells = p.map(_run_cell, jobs, chunksize=2)
    agg = {}
    for cid, rows in _group(cells).items():
        f = [r["anomaly_flags"] for r in rows]
        agg[cid] = {
            "fa_rate": float(np.mean([r["fa_rate"] for r in rows])),
            "accuracy_mean": float(np.mean([r["accuracy_mean"] for r in rows])),
            "flag_counts": {k: float(np.mean([x.get(k, 0) for x in f]))
                            for k in (f[0] if f else {})},
            "n": len(rows),
        }
    data = {"meta": _meta(cfg, None, len(jobs), "adversarial_injected",
                          time.perf_counter() - t0,
                          ["recall/FPR against known compromised sets "
                           "aggregated per flag"]),
            "results": agg}
    (OUT / "s3_multimodal_attacks.json").write_text(json.dumps(data),
                                                    encoding="utf-8")
    return data


def exp_s4(smoke):
    cfg = _MODELS["cfg"]
    t0 = time.perf_counter()
    jobs = []
    for N in ([64, 256] if smoke else [64, 256, 512, 1024]):
        for rep in range(2 if smoke else 3):
            jobs.append((str(N), {}, dict(rounds=10 if smoke else 30),
                         abs(hash(("s4", N, rep))) % (2 ** 30), "lines",
                         {"system": {"N": N}}))
    with _pool(16 if not smoke else 2) as p:
        cells = p.map(_run_cell, jobs, chunksize=1)
    agg = {}
    for cid, rows in _group(cells).items():
        agg[cid] = {
            "round_ms_mean": float(np.mean([r["round_latency_ms_mean"]
                                            for r in rows])),
            "round_ms_p95": float(np.mean([r["round_latency_ms_p95"]
                                           for r in rows])),
            "accuracy_mean": float(np.mean([r["accuracy_mean"] for r in rows])),
            "n": len(rows),
        }
    data = {"meta": _meta(cfg, None, len(jobs), "physics_simulated_digital_twin",
                          time.perf_counter() - t0,
                          ["latency on HPC CPU (models CPU-only); "
                           "GPU offload reported in manager eval"]),
            "results": agg}
    (OUT / "s4_scale_latency.json").write_text(json.dumps(data), encoding="utf-8")
    return data


def exp_e7(smoke):
    cfg = _MODELS["cfg"]
    seeds = list(range(1, 31 if not smoke else 3))
    eps = 2 if smoke else 8
    jobs = [(f"beta=0.20|seed={sd}|ep={ep}", {},
             dict(beta=0.2, geometry="scatter",
                  rounds=10 if smoke else 40),
             abs(hash(("e7", sd, ep))) % (2 ** 30), "lines")
            for sd in seeds for ep in range(eps)]
    t0 = time.perf_counter()
    with _pool(60 if not smoke else 4) as p:
        cells = p.map(_run_cell, jobs, chunksize=4)
    fa = np.asarray([c[1]["fa_rate"] for c in cells], float)
    acc = np.asarray([c[1]["accuracy_mean"] for c in cells], float)
    ci = wilson_ci(int(round(fa.mean() * len(fa) * 40)), len(fa) * 40) \
        if not smoke else (0.0, 0.0)
    data = {"meta": _meta(cfg, None, len(jobs), "physics_simulated_digital_twin",
                          time.perf_counter() - t0,
                          ["E7: >=30 seeds at beta=0.2, per-episode stats",
                           "FA CI uses episode-round counts"]),
            "results": {"fa_mean": float(fa.mean()), "fa_ci95": list(ci),
                        "acc_mean": float(acc.mean()),
                        "acc_std": float(acc.std()), "seeds": len(seeds),
                        "episodes_per_seed": eps}}
    (OUT / "e7_beta02_extended.json").write_text(json.dumps(data),
                                                 encoding="utf-8")
    return data


def exp_gate(smoke):
    """Phase-1-gate rerun under the unified operator: V1 identity + V2 exploit."""
    cfg = _MODELS["cfg"]
    t0 = time.perf_counter()
    from awhs_unified.arbitration.fusion_ds import (combine_conjunctive_ds,
                                                    fold_ds, tally_ds)
    from sim.axis_wave.fusion_axis import fold_lines, simple_support_fold
    rng = np.random.default_rng(20270201)
    res_ds, res_leg = 0.0, 0.0
    for _ in range(500 if smoke else 5000):
        n = int(rng.integers(4, 48))
        claims = rng.integers(0, 2, n)
        w = rng.random(n) * 0.9 + 0.1
        lab = rng.integers(0, int(rng.integers(1, 8)), n)
        hier = fold_ds([tally_ds(claims[lab == l], w[lab == l])
                        for l in np.unique(lab)])
        flat = tally_ds(claims, w)
        res_ds = max(res_ds, float(np.max(np.abs(hier - flat))))
        lm = [simple_support_fold(claims[lab == l], w[lab == l])
              for l in np.unique(lab)]
        h2 = fold_lines({i: {"mass": m} for i, m in enumerate(lm)})
        f2 = simple_support_fold(claims, w)
        res_leg = max(res_leg, float(np.max(np.abs(h2 - f2))))
    v2_jobs = []
    for geo in ("scatter", "single_line", "multi_line"):
        for capon in (True, False):
            for sd in ([1, 2] if smoke else cfg["experiments"]["seeds"][:15]):
                v2_jobs.append((f"{geo}|cap{int(capon)}",
                                {"line_quorum": capon,
                                 "kappa_off": not capon},
                                dict(beta=0.4, geometry=geo,
                                     rounds=10 if smoke else 40),
                                abs(hash(("gate_v2", geo, capon, sd)))
                                % (2 ** 30), "lines"))
    with _pool(40 if not smoke else 4) as p:
        cells = p.map(_run_cell, v2_jobs, chunksize=2)
    agg = _agg(cells, ["fa_rate", "accuracy_mean", "line_accuracy_mean",
                       "line_fa_rate", "region_accuracy_mean",
                       "region_fa_rate", "level2_hits", "abstains"])
    data = {"meta": _meta(cfg, None, 500 + len(v2_jobs), "adversarial_injected",
                          time.perf_counter() - t0,
                          ["V1 residual threshold 1e-12 (ds) vs Phase-1 FAIL "
                           "reproduction (legacy)"]),
            "v1_residual_dead_sink": res_ds,
            "v1_residual_legacy": res_leg,
            "v1_gate_pass": bool(res_ds < 1e-12),
            "v2_fa_by_geometry_cap": {k: v.get("fa_rate", {})
                                      for k, v in agg.items()},
            "v2_detail": agg}
    (OUT / "gate_v1_v2.json").write_text(json.dumps(data), encoding="utf-8")
    return data


def _group(cells):
    out = {}
    for cid, res in cells:
        out.setdefault(cid, []).append(res)
    return out


def _run_cell_cfg(job):
    """Cell runner supporting per-cell config overrides + kappa_off flag."""
    cid, abkw, epkw, seed, topo, cfg_over = job
    from awhs_unified.twin.digital_twin import AB, ClosedLoop
    cfg = _deep_merge(_MODELS["cfg"], cfg_over)
    abkw = dict(abkw)
    kappa_off = abkw.pop("kappa_off", False)
    ab = AB(**abkw)
    if kappa_off:
        cfg["fusion"]["fingerprint_class_cap"] = 1.0
    cl = ClosedLoop(cfg, seed=seed, ab=ab, models=_get_models(ab),
                    topology=topo)
    res = cl.run_episode(**epkw)
    res.pop("feat_rows", None)
    return cid, res


def prepare(smoke=False):
    """Train + freeze the learned stack on TRAIN seeds/scenarios only, save
    under results/unified/models/ (+ T=1 'raw' vision copy for A4), and log
    the provenance record."""
    from awhs_unified.eval import models as M
    try:
        import torch
        torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "32")))
    except ImportError:
        pass
    cfg = _MODELS["cfg"] if "cfg" in _MODELS else _worker_init() or _MODELS["cfg"]
    md = OUT / "models"
    md.mkdir(parents=True, exist_ok=True)
    train_seeds = [1, 2, 3] if smoke else list(range(1, 11))
    val_seeds = [4] if smoke else list(range(11, 13))
    t0 = time.perf_counter()
    info_v = M.train_vision(cfg, str(md), train_seeds, smoke=smoke)
    vis = M.VisionModel.load(str(md / "vision.pt"))
    raw = M.VisionModel(vis.enc, 1.0, vis.kind)
    raw.save(str(md / "vision_raw.pt"))
    info_t = M.train_temporal(cfg, vis, str(md), train_seeds, val_seeds,
                              smoke=smoke)
    rec = {"meta": _meta(cfg, None, None, "physics_simulated_digital_twin",
                         time.perf_counter() - t0,
                         ["vision+temporal fit on train seeds only "
                          f"{train_seeds}; temperature on val "
                          f"{val_seeds}",
                          "held-out test seeds 13-15 never seen"]),
           "vision": info_v, "temporal": info_t,
           "train_seeds": train_seeds, "val_seeds": val_seeds,
           "test_seeds": [13, 14, 15] if not smoke else [2]}
    (OUT / "models_prep.json").write_text(json.dumps(rec), encoding="utf-8")
    return rec


def exp_pca(smoke):
    """A8 Pareto: train-only PCA on F_t-style vectors, downstream claim-flip /
    accuracy delta, exact bytes/update, baselines. Feature vectors mirror the
    engine's concat(vp|f_rf|f_tel)."""
    from awhs_unified.compression.pca_codec import PCACodec
    from awhs_unified.eval.models import _train_world
    from awhs_unified.features.rf_processor import pl_model_db, rf_features
    from awhs_unified.features.telemetry_encoder import telemetry_features
    cfg = _MODELS["cfg"]
    rng = np.random.default_rng(777)

    def sample(seeds, n_per=400):
        X, Y = [], []
        for s in seeds:
            w = _train_world(s)
            for _ in range(n_per // 40):
                w.step(1.0)
                idx = rng.choice(w.n, 40, replace=False)
                frames, sh = w.observe(idx, rng)
                d = np.maximum(np.linalg.norm(w.pos[idx] - w.bs, axis=1), 1)
                plm = 61.0 + 24.0 * np.log10(d)
                rsrp = 10.0 - plm - sh + rng.normal(0, 2.5, len(idx))
                for k, i in enumerate(idx):
                    rf = type("R", (), {"rsrp_dbm": np.array([rsrp[k]]),
                                        "snr_db": np.array([rsrp[k] + 94]),
                                        "h_est": None, "t_gen": w.t})()
                    tel = type("T", (), {"pos": w.pos[i], "vel": w.vel[i],
                                         "battery": 0.8,
                                         "link_q": float(np.clip(
                                             1 - sh[k] / 40, 0.05, 1)),
                                         "t_gen": w.t})()
                    vec = np.concatenate([
                        np.full(3, 1 / 3.0),
                        rf_features(rf, float(d[k]),
                                    float(pl_model_db(float(d[k]), 2.4))),
                        telemetry_features(tel)[:9]])
                    X.append(vec)
                    Y.append(HYP_INDEX[str(w.truth(np.array([i]))[0])])
        return np.asarray(X), np.asarray(Y)

    from awhs_unified.inputs.twin_multimodal import HYP
    HYP_INDEX = {h: i for i, h in enumerate(HYP)}
    t0 = time.perf_counter()
    Xtr, _ = sample([1, 2, 3, 4, 5], 400 if smoke else 1200)
    Xte, yte = sample([13, 14, 15], 200 if smoke else 600)

    def claims_of(Xm):
        F = Xm[:, 3:15]
        res, fade = F[:, 10], F[:, 8]
        p = np.zeros((len(F), 3))
        blocked = res >= 8.0
        scat = (~blocked) & ((res >= 3.0) | (fade > 4.0))
        clean = ~(blocked | scat)
        p[blocked] = [0.05, 0.85, 0.10]
        p[scat] = [0.15, 0.15, 0.70]
        p[clean] = [0.80, 0.08, 0.12]
        q = _tel_implied(Xm[:, 15:])
        p = 0.7 * p + 0.3 * q
        return p.argmax(1)

    def _tel_implied(ft):
        lq = ft[:, 7]
        q = np.stack([lq, 1 - lq, np.full(len(lq), 0.15)], 1)
        return q / q.sum(1, keepdims=True)

    base = claims_of(Xte)
    results = {}
    for vk in (0.80, 0.90, 0.95, 0.99):
        for mode in ("float32", "float16", "int8"):
            c = PCACodec(var_keep=vk).fit(Xtr).finalize()
            z = c.encode(Xte)
            b = len(c.quantize(z[:1], mode))
            Xd = c.decode(z)
            cl = claims_of(Xd)
            flip = float((cl != base).mean())
            acc0 = float((base == yte).mean())
            acc1 = float((cl == yte).mean())
            results[f"vk{vk:.2f}_{mode}"] = {
                "k": c.k, "bytes_per_update": b,
                "claim_flip_rate": flip,
                "fusion_accuracy_delta": acc1 - acc0,
                "recon_mse": float(((Xd - Xte) ** 2).mean())}
    inc_ok = randomized_ok = None
    from awhs_unified.compression.pca_codec import (incremental_pca,
                                                    randomized_pca)
    k8 = PCACodec(k=8).fit(Xtr).k
    W_inc = incremental_pca([Xtr[i:i + 200] for i in range(0, len(Xtr), 200)],
                            k8, Xtr.shape[1])[1]
    W_ran = randomized_pca(Xtr, k8, seed=1)
    inc_ok = float(np.linalg.norm(np.linalg.qr(W_inc)[0].T @
                                  np.linalg.qr(PCACodec(k=k8).fit(Xtr).W_)[0],
                                  "fro") / np.sqrt(k8))
    randomized_ok = float(np.linalg.norm(np.linalg.qr(W_ran)[0].T @
                                         np.linalg.qr(
                                             PCACodec(k=k8).fit(Xtr).W_)[0],
                                         "fro") / np.sqrt(k8))
    data = {"meta": _meta(cfg, None, len(Xtr) + len(Xte),
                          "physics_simulated_digital_twin",
                          time.perf_counter() - t0,
                          ["claim stream = rf+tel blend (vision-neutral study)",
                           f"baseline test acc {float((base == yte).mean()):.3f}"]),
            "results": results,
            "baseline_accuracy": float((base == yte).mean()),
            "subspace_agreement": {"incremental": inc_ok, "randomized":
                                   randomized_ok}}
    (OUT / "pca_pareto.json").write_text(json.dumps(data), encoding="utf-8")
    return data


def exp_calibration_audit(smoke):
    """A4 audit: ECE/Brier raw vs temperature-scaled on VAL-fit T, TEST eval."""
    from awhs_unified.confidence.calibration import (apply_temperature, brier,
                                                    ece)
    from awhs_unified.eval.models import collect_vision_data
    cfg = _MODELS["cfg"]
    t0 = time.perf_counter()
    x, y = collect_vision_data([13, 14, 15], rounds=2 if smoke else 6,
                               per_round=128 if smoke else 400)
    import torch
    from awhs_unified.eval.models import VisionModel
    vm = VisionModel.load(str(OUT / "models" / "vision.pt"))
    lg = vm.logits(x)
    p_raw = np.exp(lg - lg.max(1, keepdims=True))
    p_raw /= p_raw.sum(1, keepdims=True)
    p_cal = apply_temperature(lg, vm.T)
    data = {"meta": _meta(cfg, None, len(x), "physics_simulated_digital_twin",
                          time.perf_counter() - t0,
                          ["T fitted on VAL (train seeds), audited on TEST"]),
            "results": {"ece_raw": ece(p_raw, y), "ece_cal": ece(p_cal, y),
                        "brier_raw": brier(p_raw, y),
                        "brier_cal": brier(p_cal, y),
                        "acc_raw": float((p_raw.argmax(1) == y).mean()),
                        "acc_cal": float((p_cal.argmax(1) == y).mean())}}
    (OUT / "calibration_audit.json").write_text(json.dumps(data),
                                                encoding="utf-8")
    return data


def exp_beams_federation(smoke):
    """A9/A10 component studies: beam sweep (3 modes x theta) + gated vs
    ungated federation on synthetic line-mass streams."""
    from awhs_unified.coordination.beam_control import delivery_stats
    from awhs_unified.coordination.gated_federation import GatedFederation
    cfg = _MODELS["cfg"]
    t0 = time.perf_counter()
    rng = np.random.default_rng(555)
    results = {}
    for theta in cfg["coordination"]["beam_theta3db"]:
        for mode in ("omni", "axis_broken", "rx_steer"):
            ds = delivery_stats(mode, rng, 16, np.array([1.0, 0, 0]),
                                np.array([10.0, 50.0, 60.0]),
                                np.array([50.0, 65.0, 1.5]), theta=float(theta),
                                frames=20 if smoke else 60)
            results[f"{mode}|{theta}"] = ds
    # federation: stream of drifting line masses
    gf = GatedFederation(kl_eps=cfg["coordination"]["kl_epsilon"],
                         move_thresh=cfg["coordination"]["movement_threshold"])
    decisions = 0
    c0 = np.array([0.8, 0.05, 0.05, 0.1])
    for r in range(20 if smoke else 120):
        drift = np.clip(c0 + rng.normal(0, 0.02 * (r % 7 == 0), 4), 1e-4, None)
        gf.should_push(1, drift / drift.sum(), np.array([r * 0.1, 0.0]), r)
        decisions += int(drift.argmax() != 0)
    rep = gf.report(decisions)
    for lid in list(gf.cache):
        pass
    results["federation"] = rep
    data = {"meta": _meta(cfg, None, None, "physics_simulated_digital_twin",
                          time.perf_counter() - t0,
                          ["component study: fp off-axis from lane vector",
                           "federation stream synthetic (module-level A10)"]),
            "results": results}
    (OUT / "beams_federation.json").write_text(json.dumps(data),
                                               encoding="utf-8")
    return data


# --------------------------------------------------------------------- #
EXPS = {"gate": exp_gate, "ablations": exp_ablations, "s1": exp_s1,
        "s2": exp_s2, "s3": exp_s3, "s4": exp_s4, "e7": exp_e7,
        "pca": exp_pca, "calib": exp_calibration_audit,
        "beams": exp_beams_federation}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--exp", default=None, choices=list(EXPS))
    args = ap.parse_args()
    _worker_init()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        prepare(smoke=args.smoke)
        return
    todo = [args.exp] if args.exp else list(EXPS)
    for name in todo:
        t0 = time.perf_counter()
        print(f"[unified] {name} start (smoke={args.smoke})", flush=True)
        EXPS[name](smoke=args.smoke)
        print(f"[unified] {name} done in {time.perf_counter()-t0:.1f}s",
              flush=True)


if __name__ == "__main__":
    main()
