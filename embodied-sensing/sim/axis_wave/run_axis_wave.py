"""AWHS experiment battery V0-V6 (CPU-only, real data only).

Writes results/axis_wave/v{0..6}.json, each with meta{ts, seeds, trials, cfg}.
Run:  python3 -m sim.axis_wave.run_axis_wave [--only v0,v1,...]
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from sim.common import load_cfg, make_fleet, vote_claims
from sim.fusion import HYPOTHESES, physics_veto
from sim.trust import TrustLedger
from sim.axis_wave import cluster as cl
from sim.axis_wave import wave as wv
from sim.axis_wave import fusion_axis as fa

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "axis_wave"
TRUTH = "los"
N = 256


def meta(cfg, trials, extra=None):
    m = {"ts": datetime.now(timezone.utc).isoformat(), "seeds": cfg["simulation"]["seeds"],
         "trials_per_seed": trials,
         "cfg": {"tau": cfg["fusion"]["quorum_tau"], "phi": cfg["fusion"]["physics_quorum_phi"],
                 "p_detect": cfg["physics_arbiter"]["p_detect_violation"],
                 "p_accuse": cfg["physics_arbiter"]["p_false_accuse"],
                 "kappa": cfg["trust"].get("fingerprint_class_cap", 0.25),
                 "n_agents": N, "field_width_m": wv.FIELD_W, "lane_width_m": wv.LANE_W,
                 "v_wave_m_per_frame": wv.V_WAVE, "C_frames": cl.C_FRAMES,
                 "L_max": cl.L_MAX, "k_nn": cl.K_NN, "W_probe": 8,
                 "eps_kl": 0.02, "theta_3db_deg": wv.THETA_3DB, "L_aut_m": wv.L_AUT,
                 "G_a_dbi": 24.0, "steer_j_per_node": wv.STEER_J},
         "numpy": np.__version__, "python": sys.version.split()[0]}
    if extra:
        m.update(extra)
    return m


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def stable_salt(*parts):
    s = "|".join(str(p) for p in parts)
    return sum((i + 1) * ord(c) for i, c in enumerate(s)) % 10007


def new_rng(seed, salt):
    return np.random.default_rng(seed * 100003 + salt)


def fleet_state(cfg, rng, byz_weight):
    """Honest quality + fingerprints (no byz yet)."""
    return make_fleet(cfg, rng, 0.0, n=N)


def byz_scatter(cfg, rng, q, beta):
    _, _, byz = make_fleet(cfg, rng, beta, n=N)
    return byz


def byz_lines(rng, q, labels, geo, beta, n_lines):
    """Capture whole lines greedily by weight until target weight reached."""
    target = beta * q.sum()
    order = sorted(geo, key=lambda l: -q[geo[l]["members"]].sum())
    byz = np.zeros(len(q), dtype=bool)
    acc = 0.0
    for lid in order:
        mem = geo[lid]["members"]
        byz[mem] = True
        acc += q[mem].sum()
        if acc >= target:
            break
    return byz


def byz_one_line(rng, q, labels, geo, beta):
    target = beta * q.sum()
    lid = max(geo, key=lambda l: q[geo[l]["members"]].sum())
    byz = np.zeros(len(q), dtype=bool)
    byz[geo[lid]["members"]] = True
    return byz


def make_claims(cfg, rng, q, byz):
    return vote_claims(cfg, rng, q, byz, TRUTH)


def ledger_for(cfg):
    return TrustLedger(N, {**cfg["trust"], "fingerprint_class_cap": 0.25})


# ---------------------------------------------------------------- V0
def v0(cfg):
    p = subprocess.run([sys.executable, "-m", "sim.verify"], cwd=ROOT,
                       capture_output=True, text=True, timeout=600)
    out = p.stdout + p.stderr
    npass = out.count("[PASS]")
    nfail = out.count("[FAIL]")
    d = {"meta": meta(cfg, 0, {"cmd": "python3 -m sim.verify"}),
         "pass": npass, "fail": nfail, "raw": out}
    (OUT / "v0.json").write_text(json.dumps(d, indent=2))
    print(f"[v0] verify: {npass} pass / {nfail} fail")


# ---------------------------------------------------------------- V1
def v1(cfg):
    rng = new_rng(7, 1)
    rows, worst = [], {"res": -1.0}
    n_pat = 220
    for i in range(n_pat):
        r = np.random.default_rng(1000 + i)
        q, fp, byz = make_fleet(cfg, r, float(r.uniform(0.0, 0.5)), n=N)
        claims = make_claims(cfg, r, q, byz)
        votes = [{"claim": c, "w": float(x)} for c, x in zip(claims, q)]
        vetoed = physics_veto(votes, TRUTH, cfg["physics_arbiter"]["p_detect_violation"],
                              cfg["physics_arbiter"]["p_false_accuse"], r)
        pos = r.uniform(0, wv.FIELD_W, (N, 2))
        labels, geo = cl.cluster_axes(pos, wv.LANE_W)
        m_flat = fa.flat_reference(claims, q, vetoed)
        m_awhs, _ = fa.axis_fusion(claims, q, vetoed, labels, "none", None)
        res = float(np.max(np.abs(m_flat - m_awhs)))
        rows.append({"pattern": i, "residual": res, "kind": "random"})
        if res > worst["res"]:
            worst = {"res": res, "pattern": i, "kind": "random"}
    # edge cases
    edge = {}
    r = np.random.default_rng(99)
    q = r.uniform(0.1, 0.9, N)
    labels, geo = cl.cluster_axes(r.uniform(0, wv.FIELD_W, (N, 2)), wv.LANE_W)
    # (a) all vetoed
    claims = np.full(N, "blocked", dtype=object)
    vetoed = np.ones(N, dtype=bool)
    mf = fa.flat_reference(claims, q, vetoed)
    ma, _ = fa.axis_fusion(claims, q, vetoed, labels, "none", None)
    edge["all_vetoed"] = float(np.max(np.abs(mf - ma)))
    # (b) single nonempty line
    lab2 = np.full(N, -1, dtype=int)
    mem = np.flatnonzero(labels == max(geo))
    lab2[mem] = 0
    vetoed = np.zeros(N, dtype=bool)
    claims = np.array([TRUTH if i % 3 else "blocked" for i in range(N)], dtype=object)
    mf = fa.flat_reference(claims, q, vetoed)
    ma, _ = fa.axis_fusion(claims, q, vetoed, lab2, "none", None)
    edge["single_line"] = float(np.max(np.abs(mf - ma)))
    # (c) empty lines (gaps in ids)
    lab3 = labels.copy()
    for lid in list(geo)[: max(1, len(geo) // 2)]:
        lab3[lab3 == lid] = -1
    ma, _ = fa.axis_fusion(claims, q, vetoed, lab3, "none", None)
    edge["empty_lines"] = float(np.max(np.abs(mf - ma)))
    # (d) ties
    qt = np.full(N, 0.5)
    ct = np.array([HYPOTHESES[j % 3] for j in range(N)], dtype=object)
    mf = fa.flat_reference(ct, qt, vetoed)
    ma, _ = fa.axis_fusion(ct, qt, vetoed, labels, "none", None)
    edge["ties"] = float(np.max(np.abs(mf - ma)))
    gmax = max([r_["residual"] for r_ in rows] + list(edge.values()))
    diagnosis = None
    if gmax >= 1e-9:
        from sim.fusion import combine_conjunctive
        def pure(c):
            m = np.zeros(4); m[HYPOTHESES.index(c)] = 1.0; return m
        def mix(c, w):
            m = np.zeros(4); m[HYPOTHESES.index(c)] = w; m[3] = 1 - w; return m
        # associativity probe over the conflict->unknown operator
        bad = None
        for _ in range(20000):
            cs = [HYPOTHESES[int(x)] for x in np.random.default_rng(_).integers(0, 3, 3)]
            ws = np.random.default_rng(_ + 7).uniform(0.3, 1.0, 3)
            A, B, Cc = (mix(c, w) for c, w in zip(cs, ws))
            lhs = combine_conjunctive(combine_conjunctive(A, B), Cc)
            rhs = combine_conjunctive(A, combine_conjunctive(B, Cc))
            if np.max(np.abs(lhs - rhs)) > 1e-12:
                bad = {"claims": cs, "weights": [float(x) for x in ws],
                       "left": lhs.tolist(), "right": rhs.tolist()}
                break
        # minimal 3-vote repro: three mutually contradicting pure votes
        A, B, C3 = pure("los"), pure("blocked"), pure("scatterer_moved")
        min_case = {
            "votes": [["los", 1.0], ["blocked", 1.0], ["scatterer_moved", 1.0]],
            "grouping_AB_then_C": combine_conjunctive(
                combine_conjunctive(A, B), C3).tolist(),
            "grouping_BC_then_A": combine_conjunctive(
                A, combine_conjunctive(B, C3)).tolist(),
        }
        diagnosis = {"associativity_probe": bad, "minimal_repro": min_case,
                     "cause": "combine_conjunctive maps conflict to Theta (full frame), "
                              "so conflict mass REVIVES on later same-claim votes; the "
                              "operator is commutative but NOT associative. Grouping "
                              "votes into lines changes the fold whenever lines contain "
                              "mutually contradicting claims (common under Byzantine "
                              "attack: captured lines push 'blocked' against honest 'los')."}
    d = {"meta": meta(cfg, n_pat, {"edge_cases": list(edge)}),
         "residuals": rows,
         "max_residual_random": worst, "edge_residuals": edge,
         "gate_pass": bool(gmax < 1e-9), "residual_max_overall": gmax,
         "diagnosis": diagnosis}
    (OUT / "v1.json").write_text(json.dumps(d, indent=2))
    print(f"[v1] identity: max residual {gmax:.3e} -> G1={'PASS' if gmax < 1e-9 else 'FAIL'}")


# ---------------------------------------------------------------- V2
def run_cell(cfg, seed, beta, geom, cap, p_d, trials, mode="awhs"):
    r = new_rng(seed, stable_salt(beta, geom, cap, mode, round(p_d, 2)))
    pos = r.uniform(0, wv.FIELD_W, (N, 2))
    labels, geo = cl.cluster_axes(pos, wv.LANE_W)
    q, fp, _ = make_fleet(cfg, r, 0.0, n=N)
    ledger = ledger_for(cfg)
    fa_n = live_n = n = 0
    for _ in range(trials):
        if geom == "scatter":
            byz = byz_scatter(cfg, r, q, beta)
        elif geom == "one_line":
            byz = byz_one_line(r, q, labels, geo, beta)
        else:
            byz = byz_lines(r, q, labels, geo, beta, len(geo))
        claims = make_claims(cfg, r, q, byz)
        votes = [{"claim": c, "w": float(x)} for c, x in zip(claims, q)]
        vetoed = physics_veto(votes, TRUTH, p_d, cfg["physics_arbiter"]["p_false_accuse"], r)
        if mode == "awhs":
            _, top, accepted, _ = fa.axis_decision(claims, q, vetoed, labels, cap,
                                                   ledger, cfg, node_fp=fp)
        else:
            _, top, accepted, _ = fa.flat_decision(claims, q, vetoed, cfg,
                                                   cap_mode=cap, ledger=ledger, node_fp=fp)
        fa_n += int(accepted and top == "blocked")
        live_n += int(accepted and top == TRUTH)
        n += 1
    lo, hi = wilson(fa_n, n)
    llo, lhi = wilson(live_n, n)
    return {"fa": fa_n / n, "fa_ci": [lo, hi], "liveness": live_n / n,
            "liveness_ci": [llo, lhi], "trials": n, "n_lines": len(geo)}


def v2(cfg):
    cells, t0 = [], time.perf_counter()
    for beta in [0.2, 0.3, 0.4, 0.5]:
        for geom in ["scatter", "one_line", "multi_line"]:
            for cap in ["fleet", "line"]:
                per_seed = []
                for seed in cfg["simulation"]["seeds"]:
                    per_seed.append(run_cell(cfg, seed, beta, geom, cap,
                                             cfg["physics_arbiter"]["p_detect_violation"],
                                             500, "awhs"))
                agg = {k: float(np.mean([p[k] for p in per_seed])) for k in
                       ("fa", "liveness", "n_lines")}
                lo, hi = wilson(sum(p["fa"] * p["trials"] for p in per_seed),
                                sum(p["trials"] for p in per_seed))
                cells.append({"beta": beta, "geometry": geom, "cap": cap, "fa": agg["fa"],
                              "fa_ci95": [lo, hi], "liveness": agg["liveness"]})
                print(f"[v2] b={beta} {geom:9s} cap={cap:5s} FA={agg['fa']:.4f} "
                      f"live={agg['liveness']:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    d = {"meta": meta(cfg, 500), "cells": cells}
    (OUT / "v2.json").write_text(json.dumps(d, indent=2))
    print("[v2] wrote v2.json")


# ---------------------------------------------------------------- V3
def v3(cfg):
    cells = []
    for p_d in [0.5, 0.6, 0.8, 0.95]:
        for cap in ["line", "fleet", "none"]:
            for mode in ["flat", "awhs"]:
                per_seed = [run_cell(cfg, s, 0.4, "scatter", cap, p_d, 500, mode)
                            for s in cfg["simulation"]["seeds"]]
                fa_m = float(np.mean([p["fa"] for p in per_seed]))
                lo, hi = wilson(sum(p["fa"] * p["trials"] for p in per_seed),
                                sum(p["trials"] for p in per_seed))
                cells.append({"p_detect": p_d, "cap": cap, "mode": mode, "beta": 0.4,
                              "fa": fa_m, "fa_ci95": [lo, hi],
                              "liveness": float(np.mean([p["liveness"] for p in per_seed]))})
                print(f"[v3] p_d={p_d} cap={cap:5s} {mode:4s} FA={fa_m:.4f}", flush=True)
    d = {"meta": meta(cfg, 500), "cells": cells,
         "note": "flat+cap=line is mapped to flat+none (line cap undefined without lines)"}
    (OUT / "v3.json").write_text(json.dumps(d, indent=2))
    print("[v3] wrote v3.json")


# ---------------------------------------------------------------- V4
def _try_feddqn(L, W, frames, act_frac, p_act, p_quiet, seeds):
    """Use the sibling FedDRL-RSMA repo's FedDQNAgent if importable (brief Sec. V4).
    Returns {"feddqn": {...}} or {"feddqn": {"error": ...}}."""
    out = {}
    try:
        import copy  # noqa: F401
        import sys as _sys
        import torch  # noqa: F401
        rsma = str(Path.home() / "feddrl_rsma")
        if rsma not in _sys.path:
            _sys.path.insert(0, rsma)
        import yaml
        from agents import FedDQNAgent
        rcfg = yaml.safe_load(open(Path(rsma) / "config.yaml", encoding="utf-8"))
        dcfg = {"agents": {"dqn": rcfg["agents"]["dqn"],
                           "hidden_dims": rcfg["agents"]["hidden_dims"]}}

        class LineProbeEnv:
            """Masked-DQN env shim: actions = pick a line to probe (plus stop)."""

            def __init__(self, n_lines, budget):
                self.B, self.K = 1, n_lines
                self.stop_action = n_lines
                self.budget = budget

            def dqn_state(self, x, p_rem):
                return np.concatenate([x[0], [p_rem]])

            def dqn_action_mask(self, x, p_rem):
                m = np.zeros(self.K + 1, dtype=bool)
                m[: self.K] = (x[0] < 0.5) & (p_rem > 1e-9)
                m[self.stop_action] = True
                return m

            def apply_dqn_action(self, x, p_rem, a):
                x2 = x.copy()
                if a < self.K:
                    x2[0, a] = 1.0
                    p2 = max(0.0, p_rem - 1.0 / self.K)
                    return x2, p2, p2 <= 1e-9
                return x, 0.0, True

        env = LineProbeEnv(L, W)
        rewards = []
        for seed in seeds[:8]:
            r = np.random.default_rng(seed * 17 + 5)
            drift = np.where(r.random(L) < act_frac, p_act, p_quiet)
            agent = FedDQNAgent(L + 1, L + 1, dcfg, r)
            tot, oracle = 0.0, sum(sorted(drift, reverse=True)[:W])
            for f in range(frames):
                moved = r.random(L) < drift
                x0 = np.zeros((env.B, env.K))
                x, traj, s_stop, m_stop = agent.build_schedule(env, True, f)
                chosen = np.flatnonzero(x[0] > 0.5)
                caught = int(moved[chosen].sum()) if len(chosen) else 0
                rew = caught - 0.3 * (int(moved.sum()) - caught)
                tot += rew
                agent.store_schedule(traj, s_stop, m_stop, env.stop_action, float(rew),
                                     env.dqn_state(x0, 1.0), env.dqn_action_mask(x0, 1.0))
                agent.update()
            rewards.append(tot / (oracle * frames + 1e-9))
        out["feddqn"] = {"mean_reward_ratio_vs_oracle": float(np.mean(rewards)),
                         "seeds": len(rewards), "used": "sibling FedDQNAgent (torch CPU)"}
        print(f"[v4] feddqn reward/oracle = {np.mean(rewards):.3f}", flush=True)
    except Exception as e:  # noqa: BLE001
        out["feddqn"] = {"error": repr(e), "used": "numpy contextual bandit fallback"}
        print("[v4] feddqn unavailable:", repr(e), flush=True)
    return {"results": out, "note": out}


def v4(cfg):
    from sim.experiments.run_overhead import messages_flat, messages_hybrid, energy_per_hypothesis
    d_hyp, cache = 8, 10
    cs = cfg["fleet"]["agents_per_cluster"]
    flat_m = messages_flat(N, d_hyp)
    hyb_m = messages_hybrid(N, cs, d_hyp, 0.1, cache)
    # AWHS accounting: only probed lines vote (W of L), gated pushes, same escalation term
    rng = np.random.default_rng(4)
    line_sizes = []
    for s in range(50):
        r = np.random.default_rng(500 + s)
        _, geo = cl.cluster_axes(r.uniform(0, wv.FIELD_W, (N, 2)), wv.LANE_W)
        line_sizes.append(len(geo))
    L = float(np.mean(line_sizes))
    W = 8
    probed_frac = min(1.0, W / max(L, 1.0))
    awhs_m = 2 * N * probed_frac + 2 * 3.0 + (hyb_m - 2 * N * (d_hyp / cache))
    rows = [
        {"scheme": "flat", "msgs_per_frame": flat_m,
         "energy_uj": energy_per_hypothesis(cfg, flat_m, d_hyp) * 1e6,
         "latency_ms": 1.0 + 0.1 * 20.0},
        {"scheme": "hybrid_cluster", "msgs_per_frame": round(hyb_m, 1),
         "energy_uj": energy_per_hypothesis(cfg, hyb_m, 0.1 * d_hyp) * 1e6,
         "latency_ms": 1.0 + 0.1 * 20.0},
        {"scheme": "awhs", "msgs_per_frame": round(awhs_m, 1),
         "energy_uj": energy_per_hypothesis(cfg, awhs_m, d_hyp * probed_frac) * 1e6,
         "latency_ms": 1.0 + 0.1 * 20.0},
    ]
    # contextual-bandit scheduler vs round-robin vs random (+ FedDQN if sibling repo loads)
    frames, act_frac, p_act, p_quiet = 300, 0.35, 0.5, 0.05
    results = {}
    feddqn_note = _try_feddqn(int(L), W, frames, act_frac, p_act, p_quiet,
                              cfg["simulation"]["seeds"])
    results.update(feddqn_note.pop("results", {}))
    for pol in ["qlearn", "round_robin", "random"]:
        tot, conv_hist = [], []
        for seed in cfg["simulation"]["seeds"]:
            r = np.random.default_rng(seed)
            active = r.random(int(L)) < act_frac
            drift = np.where(active, p_act, p_quiet)
            qtab = np.zeros((int(L), 9, 2))
            age = np.zeros(int(L))
            reward_cum, oracle_cum, conv = 0.0, 0.0, None
            n_act = int(active.sum())
            oracle_rate = sum(sorted(drift, reverse=True)[:W])
            for f in range(frames):
                moved = r.random(int(L)) < drift
                if pol == "qlearn":
                    state = np.clip((age // 100).astype(int), 0, 2) * 3 + \
                        np.clip((moved.astype(int) * 2), 0, 2)
                    score = qtab[np.arange(int(L)), state, 1]
                    probe = np.argsort(-score)[:W]
                elif pol == "round_robin":
                    probe = (np.arange(W) + f * W) % int(L)
                else:
                    probe = r.permutation(int(L))[:W]
                caught = moved[probe].sum()
                missed = moved[~np.isin(np.arange(int(L)), probe)].sum()
                rew = float(caught) - 0.3 * float(missed)
                reward_cum += rew
                oracle_cum += oracle_rate
                for l in probe:
                    s_ = state[l]
                    qtab[l, s_, 1] = 0.9 * qtab[l, s_, 1] + 0.1 * (1.0 if moved[l] else -0.2)
                    qtab[l, s_, 0] = 0.9 * qtab[l, s_, 0] + 0.1 * (-0.3 if moved[l] else 0.0)
                    age[l] = 0
                age[~np.isin(np.arange(int(L)), probe)] += 1
                if conv is None and reward_cum >= 0.9 * oracle_cum and f > 20:
                    conv = f
            tot.append(reward_cum)
            conv_hist.append(conv if conv is not None else frames)
        results[pol] = {"mean_cum_reward": float(np.mean(tot)),
                        "conv_frames": float(np.mean(conv_hist))}
    d = {"meta": meta(cfg, frames, {"L_mean_lines": L, "W_probe": W}),
         "traffic": rows, "ratio_awhs_over_flat": awhs_m / flat_m,
         "scheduler": results,
         "action_space": {"combinatorial": int(math.comb(int(L), W)),
                          "contextual_per_line": 9 * 2}}
    (OUT / "v4.json").write_text(json.dumps(d, indent=2))
    print(f"[v4] ratio AWHS/flat = {awhs_m/flat_m:.4f}; sched {results}")


# ---------------------------------------------------------------- V5
def v5(cfg, trials_seeds=None):
    eps_kl = 0.02
    rows = {}
    for gated in [True, False]:
        pushes, staleness, mismatch = [], [], []
        for seed in cfg["simulation"]["seeds"]:
            r = np.random.default_rng(seed * 31 + int(gated))
            pos = r.uniform(0, wv.FIELD_W, (N, 2))
            labels, geo = cl.cluster_axes(pos, wv.LANE_W)
            q, fp, _ = make_fleet(cfg, r, 0.0, n=N)
            L = len(geo)
            active = r.random(L) < 0.35
            pushed = {lid: None for lid in geo}
            last_push = {lid: 0 for lid in geo}
            n_push, stal, mism = 0, [], 0
            for t in range(40):
                if t % cl.C_FRAMES == 0 and t:
                    pos = wv.step_positions(pos, r)
                    labels, geo = cl.cluster_axes(pos, wv.LANE_W)
                    L = len(geo)
                    pushed = {lid: None for lid in geo}
                    last_push = {lid: t for lid in geo}
                fresh = {}
                for lid, g in geo.items():
                    mem = g["members"]
                    move = r.random() < (0.5 if lid % 3 == 0 else 0.05)
                    claims = np.where(r.random(len(mem)) < np.where(
                        move, 0.4, 0.9), TRUTH, "blocked").astype(object)
                    fresh[lid] = fa.simple_support_fold(claims, q[mem])
                    if pushed[lid] is None:
                        pushed[lid] = fresh[lid].copy()
                        n_push += 1
                        last_push[lid] = t
                        continue
                    kl = fa.kl_mass(fresh[lid], pushed[lid])
                    if gated:
                        if kl > eps_kl:
                            pushed[lid] = fresh[lid].copy()
                            n_push += 1
                            last_push[lid] = t
                    else:
                        pushed[lid] = fresh[lid].copy()
                        n_push += 1
                        last_push[lid] = t
                    stal.append(t - last_push[lid])
                # decision mismatch: cached fold vs fresh fold (no veto this stage)
                st_f = {k: {"mass": fresh[k], "surv_w": 1.0, "total_w": 1.0} for k in fresh}
                st_c = {k: {"mass": pushed[k], "surv_w": 1.0, "total_w": 1.0} for k in pushed}
                mf = fa.decide(fa.fold_lines(st_f), cfg["fusion"]["quorum_tau"],
                               cfg["fusion"]["physics_quorum_phi"], 1.0)
                mc = fa.decide(fa.fold_lines(st_c), cfg["fusion"]["quorum_tau"],
                               cfg["fusion"]["physics_quorum_phi"], 1.0)
                mism += int(mf != mc)
            pushes.append(n_push)
            staleness.append(float(np.mean(stal)) if stal else 0.0)
            mismatch.append(mism / 40.0)
        rows["gated" if gated else "ungated"] = {
            "pushes_per_episode": float(np.mean(pushes)),
            "pushes_ci95": [float(np.mean(pushes) - 1.96 * np.std(pushes) / 15 ** 0.5),
                            float(np.mean(pushes) + 1.96 * np.std(pushes) / 15 ** 0.5)],
            "mean_staleness_rounds": float(np.mean(staleness)),
            "decision_mismatch_rate": float(np.mean(mismatch))}
        print(f"[v5] gated={gated}: pushes={np.mean(pushes):.1f} "
              f"staleness={np.mean(staleness):.2f} mismatch={np.mean(mismatch):.3f}")
    d = {"meta": meta(cfg, 40), "rows": rows, "eps_kl": eps_kl}
    (OUT / "v5.json").write_text(json.dumps(d, indent=2))
    print("[v5] wrote v5.json")


# ---------------------------------------------------------------- V6
def v6(cfg):
    from sim.experiments.run_overhead import energy_per_hypothesis
    fp_pos = np.array([wv.FIELD_W / 2, wv.FIELD_W / 2])
    rows = []
    for theta in [4.0, 8.0, 12.0]:
        for mode in ["beam", "omni"]:
            ok_n, tot_n, drop_rc, tot_rc, e_delivered = 0, 0, 0, 0, 0.0
            for seed in cfg["simulation"]["seeds"]:
                r = np.random.default_rng(seed * 7 + int(theta))
                pos = r.uniform(0, wv.FIELD_W, (N, 2))
                labels, geo = cl.cluster_axes(pos, wv.LANE_W)
                for rnd in range(6):
                    recluster = rnd % 4 == 3
                    for lid, g in geo.items():
                        jit = 6.0 if recluster else 2.0
                        if mode == "beam":
                            p, d_ = wv.beam_p_ok(g["dir"], g["centroid"], fp_pos, r,
                                                 theta_deg=theta, align_jitter_deg=jit)
                            e = wv.beam_energy(cfg, 1, True)
                        else:
                            p, e = 0.97, wv.beam_energy(cfg, 1, False)
                        if recluster:
                            tot_rc += 1
                            drop_rc += int(r.random() > p)
                        tot_n += 1
                        ok_n += int(r.random() < p)
                        e_delivered += e / max(p, 1e-9)
                    if recluster:
                        pass  # steering cost added below
                steer = 6 / cl.C_FRAMES * N * wv.STEER_J
            rows.append({"theta_3db": theta, "mode": mode,
                         "delivery_rate": ok_n / tot_n,
                         "recluster_drop_rate": drop_rc / max(tot_rc, 1),
                         "energy_per_push_uJ": e_delivered / tot_n * 1e6,
                         "steer_energy_J_per_episode": 6 / cl.C_FRAMES * N * wv.STEER_J})
            print(f"[v6] theta={theta} {mode}: delivery={rows[-1]['delivery_rate']:.3f} "
                  f"rc_drop={rows[-1]['recluster_drop_rate']:.3f} "
                  f"E={rows[-1]['energy_per_push_uJ']:.2f}uJ")
    d = {"meta": meta(cfg, 0), "rows": rows}
    (OUT / "v6.json").write_text(json.dumps(d, indent=2))
    print("[v6] wrote v6.json")


ALL = {"v0": v0, "v1": v1, "v2": v2, "v3": v3, "v4": v4, "v5": v5, "v6": v6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    keys = list(ALL) if a.only == "all" else [x.strip() for x in a.only.split(",")]
    for k in keys:
        t0 = time.perf_counter()
        ALL[k](cfg)
        print(f"[{k}] done in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
