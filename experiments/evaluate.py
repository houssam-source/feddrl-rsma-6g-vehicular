"""Cross-seed aggregation with Student-t 95% confidence intervals (WSDM protocol)."""

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

METRICS = [
    "utility",
    "SE",
    "EE",
    "mean_aoi",
    "C_sum_mbps",
    "P_tot_w",
    "qos_viol_rate",
    "urllc_delivery_rate",
    "total_comm_bytes",
    "total_ul_bytes",
    "total_dl_bytes",
    "n_aggregations",
    "train_time_s",
    "decision_ms_mean",
]

# Metrics reported as mean +/- CI in tables (subset of raw metric keys)
TABLE_METRICS = [
    "utility", "SE", "EE", "mean_aoi", "qos_viol_rate",
    "total_comm_bytes", "n_aggregations", "train_time_s", "decision_ms_mean",
]

CURVE_KEYS = ["val_utility", "val_SE", "val_EE", "val_mean_aoi", "train_utility"]


def mean_ci(values) -> dict:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci95": float("nan"), "n": 0}
    mean = float(np.mean(arr))
    if n < 2:
        return {"mean": mean, "std": 0.0, "ci95": 0.0, "n": n}
    std = float(np.std(arr, ddof=1))
    ci = float(student_t.ppf(0.975, n - 1) * std / math.sqrt(n))
    return {"mean": mean, "std": std, "ci95": ci, "n": n}


def interpolate_curve(rounds: list, values: list, grid: np.ndarray):
    pts = [(r, v) for r, v in zip(rounds, values) if v is not None and np.isfinite(v)]
    if not pts:
        return None
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    return np.interp(grid, xs, ys)


def build_summary(cfg: dict, out_root: str = "results") -> dict:
    out = Path(out_root)
    raw_dir = out / "raw"
    records = []
    for p in sorted(raw_dir.glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            if "test_metrics" in rec:
                records.append(rec)
        except Exception as exc:
            print(f"[evaluate] skipping {p}: {exc}")

    groups: dict = {}
    for rec in records:
        gkey = f"{rec['scenario']}__{rec['operating_point']}"
        g = groups.setdefault(gkey, {
            "scenario": rec["scenario"],
            "operating_point": rec["operating_point"],
            "weights": rec["weights"],
            "n_urllc": rec["n_urllc"],
            "n_embb": rec["n_embb"],
            "speed_min_kmh": rec["speed_min_kmh"],
            "speed_max_kmh": rec["speed_max_kmh"],
            "methods": {},
        })
        m = g["methods"].setdefault(rec["method"], {"runs": []})
        m["runs"].append(rec)

    for gkey, g in groups.items():
        R = cfg["training"]["rounds"]
        grid = np.arange(R)
        for mname, m in g["methods"].items():
            runs = m["runs"]
            m["n_seeds"] = len({r["seed"] for r in runs})
            m["seeds"] = sorted({r["seed"] for r in runs})
            m["metrics"] = {
                met: mean_ci([r["test_metrics"].get(met) for r in runs]) for met in METRICS
            }
            curves = {}
            for ck in CURVE_KEYS:
                mat = []
                for r in runs:
                    hist = r.get("history") or []
                    if not hist:
                        continue
                    vals = interpolate_curve([h["round"] for h in hist], [h.get(ck) for h in hist], grid)
                    if vals is not None:
                        mat.append(vals)
                if mat:
                    arr = np.vstack(mat)
                    mean_v = np.mean(arr, axis=0)
                    n = arr.shape[0]
                    if n >= 2:
                        ci_v = student_t.ppf(0.975, n - 1) * np.std(arr, axis=0, ddof=1) / math.sqrt(n)
                    else:
                        ci_v = np.zeros_like(mean_v)
                    curves[ck] = {
                        "mean": mean_v.tolist(),
                        "ci95": ci_v.tolist(),
                        "n": n,
                    }
            curves["rounds"] = grid.tolist()
            m["curves"] = curves
            del m["runs"]

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_runs": len(records),
        "seed_list": cfg["seed_list"],
        "metrics": TABLE_METRICS,
        "groups": groups,
    }
    sum_dir = out / "summary"
    sum_dir.mkdir(parents=True, exist_ok=True)
    (sum_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_summary_csv(summary, sum_dir / "summary.csv")
    return summary


def write_summary_csv(summary: dict, path: Path):
    fields = ["scenario", "operating_point", "method", "n_seeds"]
    for met in TABLE_METRICS:
        fields.extend([f"{met}_mean", f"{met}_ci95", f"{met}_std"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for gkey in sorted(summary["groups"]):
            g = summary["groups"][gkey]
            for mname in sorted(g["methods"]):
                m = g["methods"][mname]
                row = {
                    "scenario": g["scenario"],
                    "operating_point": g["operating_point"],
                    "method": mname,
                    "n_seeds": m["n_seeds"],
                }
                for met in TABLE_METRICS:
                    st = m["metrics"][met]
                    row[f"{met}_mean"] = st["mean"]
                    row[f"{met}_ci95"] = st["ci95"]
                    row[f"{met}_std"] = st["std"]
                w.writerow(row)


if __name__ == "__main__":
    import sys
    import yaml
    cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "config.yaml"))
    s = build_summary(cfg)
    print(f"Summarized {s['n_runs']} runs across {len(s['groups'])} groups.")
