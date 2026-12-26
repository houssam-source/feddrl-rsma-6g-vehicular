"""Sec. 4.6 selection-suite analysis (revised spec): Pareto/headroom/thrashing figures,
markdown table, Wilcoxon signed-rank (Holm-corrected) headline tests, paired bootstrap CIs,
and the 'practical rule' criterion (>=70% headroom below 20 ms/slot effective latency)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

OPS = ["throughput", "energy", "freshness"]
OP_LABEL = {"throughput": "Throughput", "energy": "Energy", "freshness": "Freshness"}


def holm_correction(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min((m - i) * p, 1.0)
        prev = max(prev, adj)
        out[k] = min(prev, 1.0)
    return out


def bootstrap_ci(ep_means: list, n_boot: int = 10000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    arr = np.asarray(ep_means, dtype=float)
    boots = [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
    return float(np.percentile(boots, 97.5) - np.percentile(boots, 2.5)) / 2.0


def analyze(data: dict, seeds: list, tag: str, out_dir: Path, make_figs: bool = True):
    rules = sorted({r for k, v in data.items() if k.startswith(tag) for r in v})
    rows = []
    for op in OPS:
        op_keys = [k for k in data if k.startswith(f"{tag}__{op}__")]
        if not op_keys:
            continue
        base_key = op_keys[0].split("__")[0]
        base = {s: data[f"{base_key}__{op}__s{s}"]["baseline"]["utility"] for s in seeds
                if f"{base_key}__{op}__s{s}" in data}
        pvals = {}
        for r in rules:
            if r == "baseline":
                continue
            per_seed = []
            eps = []
            lats, thrs, hrs, dus, fr = [], [], [], [], []
            for s in seeds:
                rec = data.get(f"{base_key}__{op}__s{s}", {}).get(r)
                if not rec:
                    continue
                per_seed.append(rec["utility"])
                eps.extend(rec.get("utility_per_episode", [rec["utility"]]))
                lats.append(rec["latency_ms"]); thrs.append(rec.get("thrashing", 0.0))
                hrs.append(rec.get("headroom", np.nan)); dus.append(rec.get("delta_u", np.nan))
                fr.append(rec.get("firing_rate", np.nan))
            if len(per_seed) < 3:
                continue
            diffs = [u - base[s] for u, s in zip(per_seed, seeds) if s in base]
            try:
                p = wilcoxon(diffs).pvalue if len(diffs) >= 6 and any(d != 0 for d in diffs) else 1.0
            except Exception:
                p = 1.0
            pvals[r] = p
            rows.append({
                "tag": tag, "op": op, "rule": r, "utility": float(np.mean(per_seed)),
                "ci": bootstrap_ci(eps) if len(eps) >= 4 else float(np.std(per_seed) / np.sqrt(len(per_seed)) * 2.776),
                "latency": float(np.mean(lats)), "thrash": float(np.mean(thrs)),
                "headroom": float(np.nanmean(hrs)) if hrs and not np.isnan(hrs).all() else np.nan,
                "delta_u": float(np.nanmean(dus)) if dus and not np.isnan(dus).all() else np.nan,
                "firing": float(np.nanmean(fr)) if fr and not np.isnan(fr).all() else np.nan,
                "n_seeds": len(per_seed),
            })
        holm = holm_correction(pvals)
        for row in rows:
            if row["op"] == op:
                row["p_holm"] = holm.get(row["rule"], 1.0)

    # figures
    if not make_figs:
        print(f"[analysis] {tag}: {len(rows)} rule-op rows (figures skipped for edge scenario)")
        return rows
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4), dpi=200)
    for ax, op in zip(axes, OPS):
        sub = [r for r in rows if r["op"] == op]
        for r in sub:
            ax.errorbar(r["latency"], r["utility"], yerr=r["ci"], fmt="o", ms=5, capsize=2, lw=0.8,
                        label=r["rule"] if op == "throughput" else None)
        ax.set_xscale("log")
        ax.axvline(20, ls="--", color="#b03a48", lw=0.9)
        ax.set_xlabel("Effective latency (ms/slot)")
        ax.set_ylabel("Weighted utility")
        ax.set_title(f"({chr(97 + OPS.index(op))}) {OP_LABEL[op]}-oriented")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=5.5, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig9_selection_pareto.png", dpi=300)
    fig.savefig(out_dir / "fig9_selection_pareto.pdf")
    plt.close(fig)

    sel_rules = ["windowed-W1", "windowed-W4", "windowed-W8", "windowed-W16", "ema",
                 "weight-aware", "weight-aware-k2", "weight-aware-k4", "weight-aware-k8",
                 "windowed-W4-k2", "windowed-W4-k4", "windowed-W4-k8", "ema-k4", "ema-k8", "subset"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), dpi=200)
    x = np.arange(len(OPS))
    width = 0.8 / 5
    for i, r in enumerate(["windowed-W1", "windowed-W4", "weight-aware", "weight-aware-k4", "ema-k4"]):
        vals = [100 * next((row["headroom"] for row in rows if row["op"] == op and row["rule"] == r), np.nan) for op in OPS]
        lats = [next((row["latency"] for row in rows if row["op"] == op and row["rule"] == r), np.nan) for op in OPS]
        axes[0].bar(x + (i - 2) * width, vals, width * 0.92, label=r)
        for j, (v, lat) in enumerate(zip(vals, lats)):
            practical = (not np.isnan(v)) and v >= 0.7 and lat < 20
            if practical:
                axes[0].annotate("*", (x[j] + (i - 2) * width, v), ha="center", fontsize=10, color="#1a7a4a")
    axes[0].axhline(70, ls="--", color="#444", lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels([OP_LABEL[o] for o in OPS])
    axes[0].set_ylabel("Oracle headroom recovered (%, clamped)")
    axes[0].legend(fontsize=6.5, frameon=False)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_title("(a) Headroom (* = practical: >=70% and <20 ms)")
    for op, mk in zip(OPS, ["o", "s", "^"]):
        xs, ys = [], []
        for r in sel_rules:
            row = next((row for row in rows if row["op"] == op and row["rule"] == r), None)
            if row:
                xs.append(row["latency"]); ys.append(100 * row["headroom"] if not np.isnan(row["headroom"]) else 0)
        axes[1].plot(xs, ys, mk + "-", label=OP_LABEL[op], ms=4, lw=0.8)
    axes[1].axvline(20, ls="--", color="#b03a48", lw=0.9)
    axes[1].axhline(70, ls="--", color="#444", lw=0.8)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Effective latency (ms/slot)")
    axes[1].set_ylabel("Headroom (%)")
    axes[1].legend(fontsize=7, frameon=False)
    axes[1].grid(alpha=0.3)
    axes[1].set_title("(b) Latency axis via sensing decimation")
    fig.tight_layout()
    fig.savefig(out_dir / "fig10_selection_tradeoff.png", dpi=300)
    fig.savefig(out_dir / "fig10_selection_tradeoff.pdf")
    plt.close(fig)

    lines = [f"# Sec. 4.6 selection suite ({tag}, {len(seeds)} seeds)", "",
             "Headroom = (U_rule - U_base) / (U_oracle - U_base) per episode, clamped to [0,1]; "
             "Delta-U absolute. p_holm: Wilcoxon signed-rank rule-vs-baseline, Holm-corrected.", "",
             "| Rule | U (T) | U (E) | U (F) | Lat (ms) | Thrash | Headroom T/E/F | p_holm (min) | Firing |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rules:
        if r == "baseline":
            continue
        cells, lats, thrs, pr, fr_ = [], [], [], [], []
        hrs = []
        for op in OPS:
            row = next((row for row in rows if row["op"] == op and row["rule"] == r), None)
            cells.append(f"{row['utility']:+.3f} ± {row['ci']:.3f}" if row else "--")
            if row:
                lats.append(row["latency"]); thrs.append(row["thrash"]); pr.append(row["p_holm"])
                hrs.append(f"{100*row['headroom']:.0f}%" if not np.isnan(row["headroom"]) else "--")
                fr_.append(row["firing"])
        lat = np.mean(lats) if lats else float("nan")
        thr = np.mean(thrs) if thrs else float("nan")
        pmin = min(pr) if pr else float("nan")
        frv = next((f for f in fr_ if not np.isnan(f)), float("nan"))
        lines.append(f"| {r} | {cells[0]} | {cells[1]} | {cells[2]} | {lat:.1f} | {thr:.3f} "
                     f"| {'/'.join(hrs)} | {pmin:.4f} | {frv:.2f} |")
    Path(f"results/benchmarks/selection_table_{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[analysis] {tag}: {len(rows)} rule-op rows -> fig9/fig10 + selection_table_{tag}.md")
    return rows


def main():
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    d = json.loads(Path("results/benchmarks/selection_v2.json").read_text(encoding="utf-8"))
    seeds = sorted({int(k.split("__s")[1]) for k in d})
    analyze(d, seeds, "default", out_dir)
    de_path = Path("results/benchmarks/selection_v2_edge.json")
    if not de_path.exists():
        print("[analysis] edge results not present yet — skipping edge tables")
        return
    de = json.loads(de_path.read_text(encoding="utf-8"))
    rows_e = []
    for scn in ["K16_v120", "K8_v180", "K8_v10", "K6U2E_v120", "K2U6E_v120", "K8_shadow8", "K8_pmax20", "K8_rmin2"]:
        rows_e += analyze(de, seeds, scn, out_dir, make_figs=False)
    print(f"[analysis] edge rows: {len(rows_e)}")
    lines = ["# Sec. 4.6 edge cases (8 scenarios x T/F ops, 15 seeds)", "",
             "| Scenario | Op | Rule | U | Lat (ms) | Thrash | Headroom | Delta-U | p_holm |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows_e:
        lines.append(f"| {r['tag']} | {r['op']} | {r['rule']} | {r['utility']:+.3f} ± {r['ci']:.3f} "
                     f"| {r['latency']:.1f} | {r['thrash']:.3f} "
                     f"| {100*r['headroom']:.0f}% | {r['delta_u']:+.3f} | {r['p_holm']:.4f} |")
    Path("results/benchmarks/selection_table_edge.md").write_text("\n".join(lines), encoding="utf-8")
    print("[analysis] wrote results/benchmarks/selection_table_edge.md")


if __name__ == "__main__":
    main()
