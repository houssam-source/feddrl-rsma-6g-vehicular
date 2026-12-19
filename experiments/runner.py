"""Experiment job construction and parallel execution with per-run checkpointing.

Every (scenario, operating_point, method, seed) run is self-contained: it fits its
own training calibration split (or loads the cached one), trains/evaluates the
method, and atomically writes results/raw/<run_id>.json so interrupted suites
resume without re-running finished jobs.
"""

import copy
import json
import os
import re
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

METHOD_REGISTRY = {
    "FedDRL-RSMA": dict(mode="rsma", fixed_tau=None, full_model_fl=False),
    "FedDRL-NOMA": dict(mode="noma", fixed_tau=None, full_model_fl=False),
    "FedDRL-RSMA (fixed tau=1)": dict(mode="rsma", fixed_tau=1, full_model_fl=False),
    "FedDRL-RSMA (fixed tau=2)": dict(mode="rsma", fixed_tau=2, full_model_fl=False),
    "FedDRL-RSMA (fixed tau=4)": dict(mode="rsma", fixed_tau=4, full_model_fl=False),
    "FedDRL-RSMA (fixed tau=8)": dict(mode="rsma", fixed_tau=8, full_model_fl=False),
    "FedDRL-RSMA (fixed tau=16)": dict(mode="rsma", fixed_tau=16, full_model_fl=False),
    "FedDRL-RSMA (full-model FL)": dict(mode="rsma", fixed_tau=None, full_model_fl=True),
    "Centralized DRL": dict(kind="centralized", mode="rsma"),
    "Heuristic": dict(kind="heuristic", mode="rsma"),
}

MAIN_METHODS = [
    "FedDRL-RSMA",
    "FedDRL-NOMA",
    "FedDRL-RSMA (fixed tau=1)",
    "FedDRL-RSMA (fixed tau=4)",
    "FedDRL-RSMA (fixed tau=16)",
    "Centralized DRL",
    "Heuristic",
]

DIAGNOSTIC_METHODS = {"FedDRL-RSMA", "FedDRL-NOMA", "Heuristic"}


def slugify(text: str) -> str:
    s = text.lower().replace("=", "").replace(" ", "_")
    return re.sub(r"[^a-z0-9_.-]+", "-", s).strip("-")


def scenario_spec(cfg: dict, name: str) -> dict:
    if name == "default":
        return {
            "name": "default",
            "n_urllc": cfg["system"]["n_urllc"],
            "n_embb": cfg["system"]["n_embb"],
            "speed_min_kmh": cfg["channel"]["speed_min_kmh"],
            "speed_max_kmh": cfg["channel"]["speed_max_kmh"],
        }
    for key in ("robustness_scenarios", "edge_scenarios"):
        for sc in cfg["experiments"].get(key, []):
            if sc["name"] == name:
                return dict(sc)
    raise KeyError(f"Unknown scenario: {name}")


def apply_scenario(cfg: dict, sc: dict) -> dict:
    c = copy.deepcopy(cfg)
    c["system"]["n_urllc"] = sc["n_urllc"]
    c["system"]["n_embb"] = sc["n_embb"]
    c["channel"]["speed_min_kmh"] = sc["speed_min_kmh"]
    c["channel"]["speed_max_kmh"] = sc["speed_max_kmh"]
    c["system"]["max_speed_kmh"] = max(120.0, float(sc["speed_max_kmh"]))
    # Edge-case support: recursively merge arbitrary parameter overrides
    def _merge(dst, over):
        for k, v in over.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                _merge(dst[k], v)
            else:
                dst[k] = v
    if sc.get("overrides"):
        _merge(c, sc["overrides"])
    return c


def collect_jobs(cfg: dict, quick: bool = False) -> list[dict]:
    ecfg = cfg["experiments"]
    seeds = cfg["seed_list"][:1] if quick else cfg["seed_list"]
    ops = ["throughput"] if quick else ["throughput", "energy", "freshness"]
    jobs = []

    def add(sc_name, op, method):
        jobs.append({
            "run_id": f"{sc_name}__{op}__{slugify(method)}__s{seed}",
            "scenario": sc_name,
            "operating_point": op,
            "method": method,
            "seed": seed,
        })

    if ecfg["run_main_comparison"]:
        for op in ops:
            for m in MAIN_METHODS:
                for seed in seeds:
                    add("default", op, m)
        if ecfg["run_ablation_full_model_fl"] and not quick:
            for op in ops:
                for seed in seeds:
                    add("default", op, "FedDRL-RSMA (full-model FL)")

    if ecfg["run_fixed_tau_sensitivity"] and not quick:
        for tau in [1, 2, 4, 8, 16]:
            m = f"FedDRL-RSMA (fixed tau={tau})"
            for seed in seeds:
                add("default", "throughput", m)

    if ecfg["run_robustness"] and not quick:
        rob_methods = ecfg["robustness_methods"]
        rob_ops = [ecfg["robustness_operating_point"], "throughput"]
        for sc in ecfg["robustness_scenarios"]:
            for op in dict.fromkeys(rob_ops):
                for m in rob_methods:
                    for seed in seeds:
                        add(sc["name"], op, m)
    return list({j["run_id"]: j for j in jobs}.values())


def ensure_calibrations(jobs: list[dict], cfg: dict, out_root: str):
    """Precompute train-only calibrations once per (scenario, seed) in the parent process."""
    from env.calibration import CalibrationData, calibrate_environment
    out = Path(out_root)
    seen = set()
    for job in jobs:
        key = (job["scenario"], int(job["seed"]))
        if key in seen:
            continue
        seen.add(key)
        cal_dir = out / "calibration" / f"{job['scenario']}__s{job['seed']}"
        cal_path = cal_dir / "calibration.npz"
        if cal_path.exists():
            try:
                CalibrationData.load(cal_dir / "calibration")
                continue
            except Exception:
                pass
        sc = scenario_spec(cfg, job["scenario"])
        cfg_s = apply_scenario(cfg, sc)
        cal_dir.mkdir(parents=True, exist_ok=True)
        calibrate_environment(cfg_s, sc["n_urllc"], sc["n_embb"], seed=int(job["seed"]), out_dir=cal_dir)
    print(f"[runner] {len(seen)} train calibrations ready", flush=True)


def run_one_job(job: dict, cfg: dict, out_root: str, force: bool = False) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)

    from env.calibration import CalibrationData, calibrate_environment
    from federated.server import FederatedServer
    from agents.baselines import CentralizedDRL, run_heuristic
    from .diagnostics import collect_policy_diagnostics

    out = Path(out_root)
    run_path = out / "raw" / f"{job['run_id']}.json"
    if run_path.exists() and not force:
        try:
            prev = json.loads(run_path.read_text(encoding="utf-8"))
            if "test_metrics" in prev:
                return {"run_id": job["run_id"], "status": "cached", "test_metrics": prev["test_metrics"]}
        except Exception:
            pass

    sc = scenario_spec(cfg, job["scenario"])
    cfg_s = apply_scenario(cfg, sc)
    seed = int(job["seed"])
    cal_dir = out / "calibration" / f"{job['scenario']}__s{seed}"
    cal_path = cal_dir / "calibration.npz"
    try:
        cal = CalibrationData.load(cal_dir / "calibration")
    except Exception:
        cal = calibrate_environment(cfg_s, sc["n_urllc"], sc["n_embb"], seed=seed, out_dir=cal_dir)

    weights = cfg_s["objective"]["weights"][job["operating_point"]]
    spec = METHOD_REGISTRY[job["method"]]
    kind = spec.get("kind", "federated")
    t0 = time.perf_counter()

    dqn_sd = actor_sd = None
    if kind == "federated":
        srv = FederatedServer(
            cfg_s, sc["n_urllc"], sc["n_embb"], spec["mode"], cal, weights, seed=seed,
            fixed_tau=spec["fixed_tau"], full_model_fl=spec["full_model_fl"],
        )
        res = srv.run(verbose=False)
        dqn_sd, actor_sd = res["dqn_sd"], res["actor_sd"]
    elif kind == "centralized":
        cdr = CentralizedDRL(cfg_s, sc["n_urllc"], sc["n_embb"], spec["mode"], cal, weights, seed=seed)
        res = cdr.run()
        dqn_sd, actor_sd = res["dqn_sd"], res["actor_sd"]
    elif kind == "heuristic":
        hm = run_heuristic(cfg_s, sc["n_urllc"], sc["n_embb"], cal, weights, seed=seed, mode=spec["mode"])
        res = {"test_metrics": hm, "history": [], "agg_log": []}
    else:
        raise ValueError(f"Unknown method kind: {kind}")

    record = {
        **job,
        "weights": list(weights),
        "mode": spec["mode"],
        "fixed_tau": spec.get("fixed_tau"),
        "full_model_fl": spec.get("full_model_fl", False),
        "n_urllc": sc["n_urllc"],
        "n_embb": sc["n_embb"],
        "speed_min_kmh": sc["speed_min_kmh"],
        "speed_max_kmh": sc["speed_max_kmh"],
        "wall_time_s": time.perf_counter() - t0,
        "test_metrics": res["test_metrics"],
        "history": res["history"],
        "agg_log": res["agg_log"],
        "anchors": cal.anchors,
    }

    if job["scenario"] == "default" and job["method"] in DIAGNOSTIC_METHODS:
        if job["method"] == "Heuristic":
            from .diagnostics import collect_heuristic_diagnostics
            diag = collect_heuristic_diagnostics(cfg_s, sc, cal, weights, seed)
        else:
            diag = collect_policy_diagnostics(
                cfg_s, sc, spec["mode"], cal, weights, seed, dqn_sd, actor_sd, res.get("history", [])
            )
        diag_dir = out / "diagnostics"
        diag_dir.mkdir(parents=True, exist_ok=True)
        (diag_dir / f"{job['run_id']}.json").write_text(json.dumps(diag), encoding="utf-8")

    run_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = run_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(record), encoding="utf-8")
    tmp_path.replace(run_path)
    return {"run_id": job["run_id"], "status": "done", "test_metrics": res["test_metrics"]}


def _worker(job_cfg_args):
    job, cfg, out_root, force = job_cfg_args
    try:
        return run_one_job(job, cfg, out_root, force)
    except Exception as exc:
        return {
            "run_id": job["run_id"],
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def execute_suite(
    cfg: dict,
    out_root: str = "results",
    quick: bool = False,
    max_runs: int | None = None,
    force: bool = False,
    num_workers: int | None = None,
) -> list[dict]:
    jobs = collect_jobs(cfg, quick=quick)
    if max_runs is not None:
        jobs = jobs[:max_runs]
    nw = num_workers or cfg["experiments"]["num_workers"]
    if quick:
        nw = min(nw, 4)
        cfg = copy.deepcopy(cfg)
        cfg["training"]["rounds"] = 12
        cfg["training"]["val_episodes"] = 2
        cfg["training"]["test_episodes"] = 3
        cfg["training"]["steps_per_episode"] = 16
        cfg["training"]["eval_every_rounds"] = 4
    out = Path(out_root)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    ensure_calibrations(jobs, cfg, str(out))

    t0 = time.perf_counter()
    results = []
    n_done = 0
    print(f"[runner] {len(jobs)} jobs, {nw} workers -> {out}", flush=True)
    with ProcessPoolExecutor(max_workers=nw) as pool:
        futs = [pool.submit(_worker, (j, cfg, str(out), force)) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            n_done += 1
            if r["status"] == "error":
                log_f = out / "logs" / f"{r['run_id']}.err.log"
                log_f.write_text(r["traceback"], encoding="utf-8")
                print(f"[{n_done}/{len(jobs)}] ERROR {r['run_id']}: {r['error']}", flush=True)
            else:
                tm = r["test_metrics"]
                print(
                    f"[{n_done}/{len(jobs)}] {r['status']:6s} {r['run_id']} | "
                    f"util={tm['utility']:.4f} SE={tm['SE']:.3f} EE={tm['EE']/1e6:.2f}M "
                    f"AoI={tm['mean_aoi']:.2f} viol={tm['qos_viol_rate']*100:.1f}% "
                    f"comm={tm['total_comm_bytes']/1e6:.1f}MB ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
    n_err = sum(1 for r in results if r["status"] == "error")
    print(f"[runner] finished {len(results)} jobs ({n_err} errors) in {time.perf_counter()-t0:.1f}s", flush=True)
    return results


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--max-runs", type=int, default=None)
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    summary = execute_suite(cfg, args.out, args.quick, args.max_runs, args.force, args.workers)
    from experiments.evaluate import build_summary
    s = build_summary(cfg, args.out)
    print(f"Summarized {s['n_runs']} runs")
