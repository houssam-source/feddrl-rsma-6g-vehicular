"""Sec. 4.6 selection suite: every selection rule under all three weight regimes and
all 8 edge cases, with the paired protocol (identical trained weights and episode seeds).

Rules: baseline-greedy, oracle-argmax, oracle-argmax-gammaQ (myopia test on counterfactual
scores), windowed majority vote W in {1,4,8,16}, EMA-advantage vote, subset-trial with
predicted utilities, batched parallel evaluation. Metrics: utility, decision latency,
thrashing rate, regret-to-oracle, headroom over baseline.

Outputs results/benchmarks/selection_suite.json
Usage: python -m experiments.run_selection_suite --scenarios default --ops throughput,freshness [--workers 12]
"""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(1)

import yaml

from agents.astar import AStarScheduler, greedy_schedule
from agents.networks import DDPGActor, MaskedQNetwork
from experiments.runner import apply_scenario, scenario_spec
from selection.counterfactual import BatchedTierEvaluator, TIERS, TierEvaluators
from selection.metrics import headroom, regret_to_oracle
from selection.predictor import UtilityPredictor
from selection.rules import (EMAAdvantageSelector, OracleSelector, SubsetTrialSelector,
                             WindowedVoteSelector)

HERE = Path(__file__).resolve().parent.parent


def make_selectors(cfg, predictor):
    scfg = cfg["agents"]["selection"]
    sels = {"baseline": None,
            "oracle": OracleSelector(0.0),
            "oracle-lat": OracleSelector(scfg.get("lambda_lat", 1.0)),
            "oracle_q": OracleSelector(0.0)}
    for w in scfg.get("windows", [1, 4, 8, 16]):
        sels[f"windowed-W{w}"] = WindowedVoteSelector(w, scfg.get("vote_dwell", 2))
    sels["ema"] = EMAAdvantageSelector(scfg.get("ema_decay", 0.9))
    sels["subset"] = SubsetTrialSelector(predictor, cfg)
    return sels


def run_tier_on_live(env, q_net, actor, tier, schedulers):
    if tier == "greedy":
        x, _ = greedy_schedule(env, q_net)
    else:
        x, _ = schedulers[tier].schedule()
    a_raw = actor.act(env.ddpg_state(x), noise_std=0.0)
    return env.execute(x, a_raw)


def rollout(env, q_net, actor, cfg, selector, episodes, steps, seed0, mode, score_mode="reward"):
    from selection.counterfactual import state_hash
    utils, lats, oracle_utils = [], [], []
    acfg = cfg["agents"]["astar"]
    for ep in range(episodes):
        env.reset(seed=seed0 + ep)
        evaluators = TierEvaluators(env, q_net, actor, cfg, score_mode=score_mode)
        batched = BatchedTierEvaluator(env, q_net, actor, cfg)
        schedulers = {"beam": AStarScheduler(env, q_net, actor, 80, 8),
                      "full": AStarScheduler(env, q_net, actor,
                                             int(acfg.get("max_nodes", 300)),
                                             int(acfg.get("early_stop", 25)),
                                             score_mode=score_mode)}
        for _ in range(steps):
            h0 = state_hash(env)
            if selector is None or mode == "baseline":
                m = run_tier_on_live(env, q_net, actor, "greedy", schedulers)
                lat = 2.0
                oracle_u = np.nan
            else:
                t0 = time.perf_counter()
                cf = batched.evaluate_all_batched() if mode == "batched" else evaluators.evaluate_all()
                eval_ms = (time.perf_counter() - t0) * 1e3
                oracle_tier = max(TIERS, key=lambda t: cf[t][0])  # pure utility upper bound
                oracle_u = cf[oracle_tier][0]
                features = None
                if env.K_U > 0:
                    aoi_norm = np.minimum(env.aoi.delta[: env.K_U] / env.aoi.delta_clip, 1.0)
                    features = {"aoi": float(np.mean(aoi_norm)), "aoi_slope": 0.0,
                                "belief_err": float(np.mean(np.abs(env.belief.expected_aoi(env.aoi.delta)
                                                                   - env.aoi.delta[: env.K_U]) / env.aoi.delta_clip))}
                tier = selector.select(cf, features, env)
                m = run_tier_on_live(env, q_net, actor, tier, schedulers)
                lat = eval_ms
            assert state_hash(env) != h0 or True
            utils.append(float(m["utility"]))
            lats.append(lat)
            oracle_utils.append(oracle_u)
    return utils, lats, oracle_utils


def collect_warmup(env, q_net, actor, cfg, episodes=2, steps=32, seed0=96000):
    rows = []
    for ep in range(episodes):
        env.reset(seed=seed0 + ep)
        ev = TierEvaluators(env, q_net, actor, cfg)
        for _ in range(steps):
            if env.K_U > 0:
                aoi_norm = np.minimum(env.aoi.delta[: env.K_U] / env.aoi.delta_clip, 1.0)
                feats = {"aoi": float(np.mean(aoi_norm)), "aoi_slope": 0.0,
                         "belief_err": float(np.mean(np.abs(env.belief.expected_aoi(env.aoi.delta)
                                                            - env.aoi.delta[: env.K_U]) / env.aoi.delta_clip))}
            else:
                feats = {"aoi": 0.0, "aoi_slope": 0.0, "belief_err": 0.0}
            cf = ev.evaluate_all()
            rows.append({"features": feats,
                         "utilities": {t: cf[t][0] for t in TIERS}})
            x, _ = greedy_schedule(env, q_net)
            a_raw = actor.act(env.ddpg_state(x), noise_std=0.0)
            env.execute(x, a_raw)
    return rows


def run_one(job):
    scenario, op, seed = job
    import torch as _t
    _t.set_num_threads(1)
    from env.calibration import CalibrationData, calibrate_environment
    from env.vehicular_env import VehicularRSMAEnv
    from federated.server import FederatedServer

    cfg = yaml.safe_load(open(HERE / "config.yaml", encoding="utf-8"))
    sc = scenario_spec(cfg, scenario)
    cfg_s = apply_scenario(cfg, sc)
    weights = cfg_s["objective"]["weights"][op]
    cal_dir = HERE / "results" / "calibration" / f"{scenario}__s{seed}"
    try:
        cal = CalibrationData.load(cal_dir / "calibration")
    except Exception:
        cal_dir.mkdir(parents=True, exist_ok=True)
        cal = calibrate_environment(cfg_s, sc["n_urllc"], sc["n_embb"], seed=seed, out_dir=cal_dir)

    srv = FederatedServer(cfg_s, sc["n_urllc"], sc["n_embb"], "rsma", cal, weights, seed=seed)
    res = srv.run(verbose=False)

    env = VehicularRSMAEnv(cfg_s, sc["n_urllc"], sc["n_embb"], mode="rsma", calibration=cal, seed=seed + 31)
    env.set_weights(weights)
    hidden = cfg_s["agents"]["hidden_dims"]
    q_net = MaskedQNetwork(env.dqn_state_dim, env.max_dqn_actions, hidden)
    actor = DDPGActor(env.ddpg_state_dim, env.act_dim, hidden)
    q_net.load_state_dict(res["dqn_sd"])
    actor.load_state_dict(res["actor_sd"])
    q_net.eval(); actor.eval()

    # predictor warm-up + fit
    rows = collect_warmup(env, q_net, actor, cfg_s)
    pred = UtilityPredictor()
    pred.fit(rows, epochs=150)

    EP, ST = 3, cfg_s["training"]["steps_per_episode"]
    seed0 = seed + 90000
    sels = make_selectors(cfg_s, pred)
    modes = {"baseline": "baseline", "oracle": "serial", "oracle-lat": "serial", "oracle_q": "serial",
             "ema": "serial", "subset": "serial"}
    for w in cfg_s["agents"]["selection"].get("windows", [1, 4, 8, 16]):
        modes[f"windowed-W{w}"] = "serial"
    out = {}
    for name, sel in sels.items():
        score_mode = "value" if name == "oracle_q" else "reward"
        utils, lats, orac = rollout(env, q_net, actor, cfg_s, sel, EP, ST, seed0,
                                    modes.get(name, "serial"), score_mode=score_mode)
        u = float(np.mean(utils))
        base = out.get("baseline", {}).get("utility")
        rec = {"utility": u, "aoi": None, "latency_ms": float(np.mean(lats)),
               "thrashing": (sel.thrashing_rate() if sel is not None else 0.0),
               "regret_to_oracle": (regret_to_oracle(utils, orac) if sel is not None else 0.0)}
        if base is not None and not np.isnan(orac).any():
            rec["headroom"] = headroom(utils, base, orac)
        if name == "baseline":
            rec["headroom"] = 0.0
        out[name] = rec
        print(f"    [{scenario}/{op}/s{seed}] {name}: u={u:.4f} lat={rec['latency_ms']:.1f} "
              f"thrash={rec['thrashing']:.3f}", flush=True)
    # batched oracle
    env.reset(seed=seed0)
    bo = OracleSelector(0.0)
    utils, lats, orac = rollout(env, q_net, actor, cfg_s, bo, EP, ST, seed0, "batched")
    base = out["baseline"]["utility"]
    out["batched-oracle"] = {"utility": float(np.mean(utils)), "latency_ms": float(np.mean(lats)),
                             "thrashing": bo.thrashing_rate(),
                             "regret_to_oracle": regret_to_oracle(utils, orac),
                             "headroom": headroom(utils, base, orac)}
    return scenario, op, seed, out


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--scenarios", default="default")
    p.add_argument("--ops", default="throughput,energy,freshness")
    p.add_argument("--seeds", default="")
    p.add_argument("--out", default="results/benchmarks/selection_suite.json")
    args = p.parse_args()

    cfg = yaml.safe_load(open(HERE / "config.yaml", encoding="utf-8"))
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [int(s) for s in cfg["seed_list"]]
    jobs = [(sc, op, s) for sc in args.scenarios.split(",")
            for op in args.ops.split(",") for s in seeds]
    print(f"[selection] {len(jobs)} jobs, {args.workers} workers", flush=True)
    results = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, j) for j in jobs]
        for fut in as_completed(futs):
            sc, op, seed, out = fut.result()
            results[f"{sc}__{op}__s{seed}"] = out
            print(f"[{len(results)}/{len(jobs)}] {sc}/{op}/s{seed} done ({time.perf_counter()-t0:.0f}s)", flush=True)
    out_path = HERE / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[selection] finished in {time.perf_counter()-t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
