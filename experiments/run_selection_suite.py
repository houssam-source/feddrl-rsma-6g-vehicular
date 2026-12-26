"""Sec. 4.6 selection suite (revised spec): every rule under all three weight regimes and
all 8 edge cases; >= 15 seeds; paired protocol; clamped headroom with absolute Delta-U;
Wilcoxon signed-rank + Holm correction computed in experiments/selection_report.py.

Rules: baseline-greedy; oracle (pure-utility upper bound); oracle-lat lambda sweep
{0.01, 0.1, 0.5, 1}; oracle_q (gamma-Q on counterfactual scores); windowed majority vote
W in {1,4,8,16}; EMA-advantage; weight-aware window (new rule 4); sensing-interval
decimation k in {2,4,8} over windowed/EMA/weight-aware (rule 5); subset-trial with
auto-tuned trigger thresholds and logged firing rate (rule 6); batched parallel
evaluation with 1e-12 equivalence (rule 7, verified in experiments/verify.py).

Outputs results/benchmarks/selection_suite.json (or --out).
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
from selection.rules import (DecimatedSelector, EMAAdvantageSelector, OracleSelector,
                             SubsetTrialSelector, WeightAwareWindowSelector,
                             WindowedVoteSelector)

HERE = Path(__file__).resolve().parent.parent
SEEDS_15 = list(range(42, 57))


def make_selectors(cfg, predictor, weights):
    scfg = cfg["agents"]["selection"]
    sels = {"baseline": None,
            "oracle": OracleSelector(0.0),
            "oracle_q": OracleSelector(0.0),
            "oracle-lat": OracleSelector(1.0)}
    for lam in (0.01, 0.1, 0.5):
        sels[f"oracle-lat-{lam}"] = OracleSelector(lam)
    for w in scfg.get("windows", [1, 4, 8, 16]):
        sels[f"windowed-W{w}"] = WindowedVoteSelector(w, scfg.get("vote_dwell", 2))
    sels["ema"] = EMAAdvantageSelector(scfg.get("ema_decay", 0.9))
    sels["weight-aware"] = WeightAwareWindowSelector(weights)
    for k in (2, 4, 8):
        sels[f"weight-aware-k{k}"] = DecimatedSelector(WeightAwareWindowSelector(weights), k)
        sels[f"windowed-W4-k{k}"] = DecimatedSelector(WindowedVoteSelector(4, 2), k)
    sels["ema-k4"] = DecimatedSelector(EMAAdvantageSelector(0.9), 4)
    sels["ema-k8"] = DecimatedSelector(EMAAdvantageSelector(0.9), 8)
    sels["subset"] = SubsetTrialSelector(predictor, cfg)
    return sels


def run_tier_on_live(env, q_net, actor, tier, schedulers):
    if tier == "greedy":
        x, _ = greedy_schedule(env, q_net)
    else:
        x, _ = schedulers[tier].schedule()
    a_raw = actor.act(env.ddpg_state(x), noise_std=0.0)
    return env.execute(x, a_raw)


def rollout(env, q_net, actor, cfg, selector, episodes, steps, seed0, mode,
            score_mode="reward"):
    utils, lats, oracle_utils = [], [], []
    acfg = cfg["agents"]["astar"]
    k = getattr(selector, "k", 1) if selector is not None else 1
    for ep in range(episodes):
        env.reset(seed=seed0 + ep)
        evaluators = TierEvaluators(env, q_net, actor, cfg, score_mode=score_mode)
        batched = BatchedTierEvaluator(env, q_net, actor, cfg)
        schedulers = {"beam": AStarScheduler(env, q_net, actor, 80, 8),
                      "full": AStarScheduler(env, q_net, actor,
                                             int(acfg.get("max_nodes", 300)),
                                             int(acfg.get("early_stop", 25)),
                                             score_mode=score_mode)}
        for slot in range(steps):
            if selector is None or mode == "baseline":
                m = run_tier_on_live(env, q_net, actor, "greedy", schedulers)
                lat = 2.0
                oracle_u = np.nan
            else:
                cf = None
                lat = 0.5
                if slot % k == 0:
                    t0 = time.perf_counter()
                    cf = (batched.evaluate_all_batched() if mode == "batched"
                          else evaluators.evaluate_all())
                    lat = (time.perf_counter() - t0) * 1e3
                if cf is not None:
                    oracle_tier = max(TIERS, key=lambda t: cf[t][0])
                    oracle_u = cf[oracle_tier][0]
                features = None
                if env.K_U > 0:
                    aoi_norm = np.minimum(env.aoi.delta[: env.K_U] / env.aoi.delta_clip, 1.0)
                    features = {"aoi": float(np.mean(aoi_norm)), "aoi_slope": 0.0,
                                "belief_err": float(np.mean(np.abs(env.belief.expected_aoi(env.aoi.delta)
                                                                   - env.aoi.delta[: env.K_U]) / env.aoi.delta_clip))}
                tier = selector.select(cf, features, env)
                m = run_tier_on_live(env, q_net, actor, tier, schedulers)
            utils.append(float(m["utility"]))
            lats.append(lat)
            oracle_utils.append(oracle_u if selector is not None and cf is not None else np.nan)
    return utils, lats, oracle_utils


def collect_warmup(env, q_net, actor, cfg, episodes=2, steps=32, seed0=96000):
    rows = []
    for ep in range(episodes):
        env.reset(seed=seed0 + ep)
        ev = TierEvaluators(env, q_net, actor, cfg)
        aoi_prev = None
        for _ in range(steps):
            if env.K_U > 0:
                aoi_norm = np.minimum(env.aoi.delta[: env.K_U] / env.aoi.delta_clip, 1.0)
                slope = float(np.mean(aoi_norm - aoi_prev)) if aoi_prev is not None else 0.0
                aoi_prev = aoi_norm
                feats = {"aoi": float(np.mean(aoi_norm)), "aoi_slope": slope,
                         "belief_err": float(np.mean(np.abs(env.belief.expected_aoi(env.aoi.delta)
                                                            - env.aoi.delta[: env.K_U]) / env.aoi.delta_clip))}
            else:
                feats = {"aoi": 0.0, "aoi_slope": 0.0, "belief_err": 0.0}
            cf = ev.evaluate_all()
            rows.append({"features": feats, "utilities": {t: cf[t][0] for t in TIERS}})
            x, _ = greedy_schedule(env, q_net)
            a_raw = actor.act(env.ddpg_state(x), noise_std=0.0)
            env.execute(x, a_raw)
    return rows


def tune_subset_thresholds(rows):
    """Pick (thr_belief, thr_aoi) so the trigger firing rate lands in [0.1, 0.5] (spec)."""
    best, best_dist = (0.15, 0.02), 1e9
    g_u = np.array([r["utilities"]["greedy"] for r in rows])
    b_e = np.array([r["features"]["belief_err"] for r in rows])
    sl = np.array([r["features"]["aoi_slope"] for r in rows])
    for tb in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
        for ta in (0.005, 0.01, 0.02, 0.05, 0.1):
            fire = np.mean((g_u < 0) | (b_e > tb) | (sl > ta))
            d = abs(fire - 0.3)
            if 0.1 <= fire <= 0.5 and d < best_dist:
                best, best_dist = (tb, ta), d
    return best


def run_one(job):
    scenario, op, seed, only = job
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

    cache = HERE / "results" / "model_cache" / f"{scenario}__{op}__s{seed}.pt"
    if cache.exists():
        blob = _t.load(cache, weights_only=True)
        res = {"dqn_sd": blob["dqn_sd"], "actor_sd": blob["actor_sd"]}
    else:
        srv = FederatedServer(cfg_s, sc["n_urllc"], sc["n_embb"], "rsma", cal, weights, seed=seed)
        res = srv.run(verbose=False)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(f".tmp-{os.getpid()}-{time.time_ns()}.pt")
        _t.save({"dqn_sd": res["dqn_sd"], "actor_sd": res["actor_sd"]}, tmp)
        os.replace(tmp, cache)

    env = VehicularRSMAEnv(cfg_s, sc["n_urllc"], sc["n_embb"], mode="rsma", calibration=cal, seed=seed + 31)
    env.set_weights(weights)
    hidden = cfg_s["agents"]["hidden_dims"]
    q_net = MaskedQNetwork(env.dqn_state_dim, env.max_dqn_actions, hidden)
    actor = DDPGActor(env.ddpg_state_dim, env.act_dim, hidden)
    q_net.load_state_dict(res["dqn_sd"])
    actor.load_state_dict(res["actor_sd"])
    q_net.eval(); actor.eval()

    rows, pred, tb, ta = [], None, 0.15, 0.02
    if only is None or "subset" in only:
        rows = collect_warmup(env, q_net, actor, cfg_s)
        pred = UtilityPredictor()
        pred.fit(rows, epochs=150)
        tb, ta = tune_subset_thresholds(rows)
    cfg_s["agents"]["selection"]["trigger_belief_err"] = tb
    cfg_s["agents"]["selection"]["trigger_aoi_slope"] = ta

    EP, ST = 3, cfg_s["training"]["steps_per_episode"]
    seed0 = seed + 90000
    sels = make_selectors(cfg_s, pred, weights)
    if only is not None:
        sels = {k: v for k, v in sels.items() if k in only}
    out = {}
    base_utils = None
    # reference rollouts: baseline + pure-utility oracle per score mode (computed once)
    base_utils, _, _ = rollout(env, q_net, actor, cfg_s, None, EP, ST, seed0, "baseline")
    orac_reward, _, _ = rollout(env, q_net, actor, cfg_s, OracleSelector(0.0), EP, ST, seed0, "serial")
    orac_value, _, _ = rollout(env, q_net, actor, cfg_s, OracleSelector(0.0), EP, ST, seed0,
                               "serial", score_mode="value")
    orac_ref = {"reward": [float(np.mean(orac_reward[i * ST:(i + 1) * ST])) for i in range(EP)],
                "value": [float(np.mean(orac_value[i * ST:(i + 1) * ST])) for i in range(EP)]}
    for name, sel in sels.items():
        if name == "baseline":
            utils = base_utils
            lats = [2.0] * len(base_utils)
            rec = {"utility": float(np.mean(utils)), "latency_ms": 2.0, "thrashing": 0.0,
                   "utility_per_episode": [float(np.mean(utils[i * ST:(i + 1) * ST])) for i in range(EP)],
                   "headroom": 0.0, "delta_u": 0.0}
            out[name] = rec
            continue
        score_mode = "value" if name == "oracle_q" else "reward"
        utils, lats, orac = rollout(env, q_net, actor, cfg_s, sel, EP, ST, seed0,
                                    "serial", score_mode=score_mode)
        rule_eps = [float(np.mean(utils[i * ST:(i + 1) * ST])) for i in range(EP)]
        hr, d_u, clamped = headroom(rule_eps, base_utils, orac_ref[score_mode])
        rec = {"utility": float(np.mean(utils)), "latency_ms": float(np.mean(lats)),
               "thrashing": sel.thrashing_rate(),
               "utility_per_episode": rule_eps,
               "regret_to_oracle": regret_to_oracle(rule_eps, orac_ref[score_mode]),
               "headroom": hr, "delta_u": d_u, "headroom_clamped": clamped}
        if hasattr(sel, "firing_rate"):
            rec["firing_rate"] = sel.firing_rate
        out[name] = rec
    if only is None or "batched-oracle" in only:
        env.reset(seed=seed0)
        bo = OracleSelector(0.0)
        utils, lats, orac = rollout(env, q_net, actor, cfg_s, bo, EP, ST, seed0, "batched")
        bo_eps = [float(np.mean(utils[i * ST:(i + 1) * ST])) for i in range(EP)]
        hr, d_u, clamped = headroom(bo_eps, base_utils, orac_ref["reward"])
        out["batched-oracle"] = {"utility": float(np.mean(utils)), "latency_ms": float(np.mean(lats)),
                                 "thrashing": bo.thrashing_rate(),
                                 "regret_to_oracle": regret_to_oracle(bo_eps, orac_ref["reward"]),
                                 "headroom": hr, "delta_u": d_u, "headroom_clamped": clamped,
                                 "utility_per_episode": bo_eps}
    firing = out.get('subset', {}).get('firing_rate', 0)
    print(f"    [{scenario}/{op}/s{seed}] subset firing={firing:.2f} "
          f"thr=({tb},{ta}) done", flush=True)
    return scenario, op, seed, out


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--scenarios", default="default")
    p.add_argument("--ops", default="throughput,energy,freshness")
    p.add_argument("--seeds", default="")
    p.add_argument("--out", default="results/benchmarks/selection_suite.json")
    p.add_argument("--selectors", default="",
                   help="comma list to run a subset of selectors (e.g. batched-oracle); "
                        "output contains only baseline + refs + the requested selectors")
    args = p.parse_args()

    cfg = yaml.safe_load(open(HERE / "config.yaml", encoding="utf-8"))
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else SEEDS_15
    only = frozenset(args.selectors.split(",")) if args.selectors else None
    jobs = [(sc, op, s, only) for sc in args.scenarios.split(",")
            for op in args.ops.split(",") for s in seeds]
    print(f"[selection] {len(jobs)} jobs ({len(seeds)} seeds), {args.workers} workers", flush=True)

    # Precompute calibrations in the parent process (no worker race)
    from env.calibration import CalibrationData, calibrate_environment
    for sc_name in {j[0] for j in jobs}:
        sc = scenario_spec(cfg, sc_name)
        cfg_s = apply_scenario(cfg, sc)
        for seed in seeds:
            cal_dir = HERE / "results" / "calibration" / f"{sc_name}__s{seed}"
            try:
                CalibrationData.load(cal_dir / "calibration")
            except Exception:
                cal_dir.mkdir(parents=True, exist_ok=True)
                calibrate_environment(cfg_s, sc["n_urllc"], sc["n_embb"], seed=seed, out_dir=cal_dir)
        print(f"[selection] calibration ready: {sc_name}", flush=True)

    results = {}
    errors = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, j) for j in jobs]
        for fut in as_completed(futs):
            try:
                sc, op, seed, out = fut.result()
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                print(f"[error] {exc}", flush=True)
                continue
            results[f"{sc}__{op}__s{seed}"] = out
            print(f"[{len(results)}/{len(jobs)}] {sc}/{op}/s{seed} ({time.perf_counter()-t0:.0f}s)", flush=True)
    out_path = HERE / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[selection] finished in {time.perf_counter()-t0:.0f}s -> {out_path} ({len(errors)} errors)")


if __name__ == "__main__":
    main()
