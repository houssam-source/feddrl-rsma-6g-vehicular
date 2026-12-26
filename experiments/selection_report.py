"""Sec. 4.6 selection-suite analysis: Pareto/headroom/thrashing figure + markdown table."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RULES = ["baseline", "oracle", "oracle-lat", "oracle_q", "windowed-W1", "windowed-W4",
         "windowed-W8", "windowed-W16", "ema", "subset", "batched-oracle"]
OPS = ["throughput", "energy", "freshness"]
OP_LABEL = {"throughput": "Throughput", "energy": "Energy", "freshness": "Freshness"}


def aggregate(data: dict):
    agg = {}
    for op in OPS:
        for r in RULES:
            us, ls, ts, hs = [], [], [], []
            for s in range(42, 47):
                rec = data.get(f"default__{op}__s{s}", {}).get(r)
                if not rec:
                    continue
                us.append(rec["utility"]); ls.append(rec["latency_ms"]); ts.append(rec["thrashing"])
                if "headroom" in rec:
                    hs.append(rec["headroom"])
            if us:
                agg[(op, r)] = {
                    "utility": float(np.mean(us)), "utility_ci": float(np.std(us, ddof=1) / np.sqrt(len(us)) * 2.776) if len(us) > 1 else 0.0,
                    "latency": float(np.mean(ls)), "thrash": float(np.mean(ts)),
                    "headroom": float(np.mean(hs)) if hs else None, "n": len(us),
                }
    return agg


def main():
    data = json.loads(Path("results/benchmarks/selection_suite.json").read_text(encoding="utf-8"))
    agg = aggregate(data)
    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    colors = plt.cm.tab10(np.linspace(0, 1, len(RULES)))
    cmap = {r: colors[i] for i, r in enumerate(RULES)}

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), dpi=200)
    for ax, op in zip(axes, OPS):
        for r in RULES:
            a = agg.get((op, r))
            if not a:
                continue
            ax.errorbar(a["latency"], a["utility"], xerr=0, yerr=a["utility_ci"],
                        fmt="o" if not r.startswith("windowed") else "s",
                        color=cmap[r], ms=6 if r not in ("oracle", "baseline") else 9,
                        capsize=2, lw=0.8, label=r if op == "throughput" else None)
        ax.set_xlabel("Decision latency (ms/slot)")
        ax.set_ylabel("Weighted utility")
        ax.set_title(f"({chr(97 + OPS.index(op))}) {OP_LABEL[op]}-oriented")
        ax.grid(alpha=0.3)
        ax.set_xscale("log")
    axes[0].legend(fontsize=6, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig9_selection_pareto.png", dpi=300)
    fig.savefig(fig_dir / "fig9_selection_pareto.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), dpi=200)
    x = np.arange(len(OPS))
    width = 0.8 / 5
    for i, r in enumerate(["windowed-W1", "windowed-W4", "windowed-W8", "windowed-W16", "ema"]):
        vals = [100 * (agg.get((op, r), {}).get("headroom") or 0) for op in OPS]
        axes[0].bar(x + (i - 2) * width, vals, width * 0.92, label=r, color=cmap[r])
    axes[0].axhline(100, ls="--", color="#444", lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels([OP_LABEL[o] for o in OPS])
    axes[0].set_ylabel("Oracle headroom recovered (%)")
    axes[0].legend(fontsize=7, frameon=False)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_title("(a) Headroom: practical rules vs. per-slot oracle")
    ws = ["windowed-W1", "windowed-W4", "windowed-W8", "windowed-W16", "ema"]
    for op, mk in zip(OPS, ["o", "s", "^"]):
        axes[1].plot([agg[(op, r)]["thrash"] * 100 for r in ws], [100 * agg[(op, r)]["headroom"] for r in ws],
                     mk + "-", label=OP_LABEL[op], ms=5)
    axes[1].set_xlabel("Thrashing rate (switches/slot, %)")
    axes[1].set_ylabel("Headroom recovered (%)")
    axes[1].legend(fontsize=7, frameon=False)
    axes[1].grid(alpha=0.3)
    axes[1].set_title("(b) Thrashing vs. headroom trade-off")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig10_selection_tradeoff.png", dpi=300)
    fig.savefig(fig_dir / "fig10_selection_tradeoff.pdf")
    plt.close(fig)

    lines = ["# Sec. 4.6 Selection suite results (default scenario, 5 seeds, mean ± 95% CI)", "",
             "| Rule | U (T) | U (E) | U (F) | Latency (ms) | Thrashing | Headroom (T/E/F) |", "|---|---|---|---|---|---|---|"]
    for r in RULES:
        cells = []
        for op in OPS:
            a = agg.get((op, r))
            cells.append(f"{a['utility']:+.3f} ± {a['utility_ci']:.3f}" if a else "--")
        lat = np.mean([agg[(op, r)]["latency"] for op in OPS if (op, r) in agg])
        thr = np.mean([agg[(op, r)]["thrash"] for op in OPS if (op, r) in agg])
        hr = "/".join(f"{100*(agg[(op,r)]['headroom'] or 0):.0f}%" if (op, r) in agg and agg[(op, r)]["headroom"] is not None else "--" for op in OPS)
        lines.append(f"| {r} | {cells[0]} | {cells[1]} | {cells[2]} | {lat:.1f} | {thr:.3f} | {hr} |")
    Path("results/benchmarks/selection_table.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote fig9/fig10 + selection_table.md")


if __name__ == "__main__":
    main()
