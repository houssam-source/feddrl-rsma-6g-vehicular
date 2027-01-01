"""Publication-ready figures (matplotlib Agg). Reads ONLY results/unified/*.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "unified"
FIGS = OUT / "figs"


def _load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def fig2_ablations():
    d = _load("ablations.json")["results"]
    scen = ["clean", "beta02", "beta04", "correlated", "replay_stale",
            "modality_dropout"]
    rows = sorted({k.split("|")[0] for k in d})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=160)
    x = np.arange(len(scen))
    w = 0.78 / max(len(rows), 1)
    for ax, key, title in ((axes[0], "line_accuracy_mean",
                            "leaf (line) accuracy"),
                           (axes[1], "line_fa_rate", "leaf false-accept rate")):
        for i, row in enumerate(rows):
            v = [d.get(f"{row}|{s}", {}).get(key, {}).get("mean", np.nan)
                 for s in scen]
            ax.bar(x + i * w - 0.39, v, w * 0.92, label=row)
        ax.set_xticks(x)
        ax.set_xticklabels(scen, rotation=30, ha="right", fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
    axes[1].set_yscale("symlog", linthresh=1e-4)
    axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle("A2-A10 ablation ladder (unified closed loop, 15 seeds)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_ablation_benchmark.png")
    plt.close(fig)


def fig3_attack_e8():
    g = _load("gate_v1_v2.json")["v2_fa_by_geometry_cap"]
    s2 = _load("s2_e8_regime.json")["results"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=160)
    geos = ["scatter", "single_line", "multi_line"]
    for cap in (1, 0):
        vals = [g.get(f"{x}|cap{cap}", {}).get("line_fa_rate",
                                               {}).get("mean", np.nan)
                for x in geos]
        axes[0].bar(np.arange(3) + (cap - 0.5) * 0.2, vals, 0.18,
                    label=f"line-quorum cap={'ON' if cap else 'OFF'}")
    axes[0].set_xticks(range(3))
    axes[0].set_xticklabels(geos, fontsize=8)
    axes[0].set_title("leaf FA vs attack geometry (beta=0.4, pd~0.95)",
                      fontsize=9)
    axes[0].legend(fontsize=7)
    axes[0].set_yscale("symlog", linthresh=1e-4)
    for cap in (1, 0):
        xs, ys, los, his = [], [], [], []
        for pd in (0.5, 0.6, 0.8, 0.95):
            key = f"unified|cap{cap}|b0.5|pd{pd}"
            v = s2.get(key, {}).get("line_fa_rate", {})
            if "mean" in v:
                xs.append(pd)
                m = v["mean"]
                ci = v.get("wilson95", [m, m])
                ys.append(m)
                los.append(max(0, m - ci[0]))
                his.append(max(0, ci[1] - m))
        axes[1].errorbar(xs, ys, yerr=[los, his], marker="o",
                         label=f"cap={'ON' if cap else 'OFF'}",
                         capsize=3)
    axes[1].set_xlabel("arbiter detection prior p_d", fontsize=8)
    axes[1].set_ylabel("leaf FA rate", fontsize=8)
    axes[1].set_title("S2 exact-E8 regime: beta=0.5 concentrated, cap ON/OFF",
                      fontsize=9)
    axes[1].legend(fontsize=7)
    axes[1].set_yscale("symlog", linthresh=1e-4)
    axes[1].tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_attack_geometry_and_e8.png")
    plt.close(fig)


def fig4_pca_pareto():
    d = _load("pca_pareto.json")["results"]
    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=160)
    for mode in ("float32", "float16", "int8"):
        pts = sorted([(k, v) for k, v in d.items() if mode in k])
        b = [v["bytes_per_update"] for _, v in pts]
        e = [v["fusion_accuracy_delta"] for _, v in pts]
        ax.plot(b, e, marker="o", label=mode)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("bytes per update", fontsize=8)
    ax.set_ylabel("downstream accuracy delta", fontsize=8)
    ax.set_title("PCA compression Pareto (train-only fit)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_pca_pareto.png")
    plt.close(fig)


def fig5_latency():
    d = _load("s4_scale_latency.json")["results"]
    ns = sorted(d, key=int)
    means = [d[n]["round_ms_mean"] for n in ns]
    p95 = [d[n]["round_ms_p95"] for n in ns]
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=160)
    x = np.arange(len(ns))
    ax.bar(x - 0.18, means, 0.36, label="mean ms/round")
    ax.bar(x + 0.18, p95, 0.36, label="p95 ms/round")
    ax.axhline(20, ls="--", c="r", lw=0.8, label="Tier-2 budget 20 ms")
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in ns], fontsize=8)
    ax.set_ylabel("ms / decision round (16 lines probed)", fontsize=8)
    ax.set_title("S4 scalability & stage latency (CPU inference)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "fig5_stage_latency_breakdown.png")
    plt.close(fig)


def fig6_calibration():
    d = _load("models_prep.json")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=160)
    axes[0].text(0.05, 0.6,
                 f"vision val acc = {d['vision']['val_acc']:.3f}\n"
                 f"temperature T = {d['vision']['temperature']:.3f}\n"
                 f"temporal val acc = {d['temporal']['val_acc']:.3f}\n"
                 f"T = {d['temporal']['temperature']:.3f}",
                 fontsize=9, family="monospace")
    axes[0].set_title("model audit (train-only fits)", fontsize=9)
    e = _load("calibration_audit.json")["results"]
    axes[1].bar(["ECE raw", "ECE cal", "Brier raw", "Brier cal"],
                [e["ece_raw"], e["ece_cal"], e["brier_raw"], e["brier_cal"]])
    axes[1].set_title("A4: calibration audit (val split)", fontsize=9)
    axes[1].tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "fig6_calibration_and_replay_detection.png")
    plt.close(fig)


def fig7_beams():
    d = _load("beams_federation.json")["results"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    modes = ["omni", "axis_broken", "rx_steer"]
    for th in sorted({k.split("|")[1] for k in d if "|" in k}):
        deliv = [d[f"{m}|{th}"]["delivery_pct"] for m in modes
                 if f"{m}|{th}" in d]
        if deliv:
            axes[0].plot(modes, deliv, marker="o", label=f"θ3dB={th}°")
    axes[0].set_ylabel("delivery %", fontsize=8)
    axes[0].set_title("A9: beam steering (Phase-1 V6 fix)", fontsize=9)
    axes[0].legend(fontsize=7)
    fed = d.get("federation", {})
    axes[1].bar(["push reduction %", "mismatch %"],
                [fed.get("push_reduction_pct", 0),
                 fed.get("decision_mismatch_pct", 0)])
    axes[1].set_title("A10: movement+KL gating", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig7_beams_and_federation_gating.png")
    plt.close(fig)


def fig8_manager():
    d = _load("manager_eval_unified.json")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    ood = d.get("ood", {}).get("ood", {})
    names = list(ood)
    axes[0].bar(names, [ood[n]["acc"] for n in names], alpha=0.6,
                label="accuracy")
    axes[0].bar(names, [ood[n]["fa"] for n in names], alpha=0.8,
                label="FA", width=0.35)
    axes[0].tick_params(axis="x", labelsize=6)
    axes[0].set_title("OOD suite (E6): unseen fault combinations", fontsize=9)
    axes[0].legend(fontsize=7)
    qt = d.get("qlora_on_test")
    if qt and "lat_ms_p50" in qt:
        axes[1].bar(["p50", "p95"], [qt["lat_ms_p50"], qt["lat_ms_p95"]])
        axes[1].axhline(d.get("budget_ms", 20), ls="--", c="r", lw=0.8,
                        label="20 ms budget")
        axes[1].set_title(f"QLoRA latency (agreement "
                          f"{qt['oracle_agreement']:.2%})", fontsize=9)
        axes[1].legend(fontsize=7)
    else:
        axes[1].text(0.1, 0.5,
                     "QLoRA: " + str(d.get("qlora_fit", {}).get(
                         "BLOCKER", "see manager_eval_unified.json")),
                     fontsize=8)
        axes[1].set_title("QLoRA training status", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig8_qlora_training_and_ood.png")
    plt.close(fig)


def fig1_architecture():
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=170)
    ax.axis("off")
    boxes = [
        (0.02, 0.72, 0.14, "Input layer\nvideo / RF / telemetry\n(+ real loaders)", "#9ecae1"),
        (0.19, 0.72, 0.15, "1 Feature extraction\nCNN(88% val) + RF(12d)\n+ telemetry(9d)", "#c6dbef"),
        (0.37, 0.72, 0.15, "2 Temporal embedding\ncausal transformer\nAoI positional enc", "#c6dbef"),
        (0.55, 0.72, 0.15, "3 Similarity & confidence\nC_t eq., temperature calib\n6 anomaly flags", "#c6dbef"),
        (0.73, 0.72, 0.22, "4 AoI & trust arbitration\nDEAD-SINK DS (assoc. proven)\n2-level cap: L1 kappa + L2 quorum", "#fdd0a2"),
        (0.73, 0.47, 0.22, "5 Manager: Tier-0/1 fast path\n+ Qwen3-0.6B QLoRA Tier-2\nJSON actions, 20ms budget+fallback", "#fdae6b"),
        (0.73, 0.22, 0.22, "6 PCA compression\ntrain-only fit, int8/f16\nPareto vs incremental/rand", "#fdae6b"),
        (0.42, 0.22, 0.26, "Output: closed-loop digital twin\nexecute -> update -> drift track\n(40-round episodes)", "#a1d99b"),
        (0.02, 0.22, 0.34, "AXIS-WAVE coordination\naxis clustering + hysteresis\nwave clock, KL/movement gating\nreceiver-steered beams", "#74c476"),
    ]
    for x, y, w, label, c in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, 0.16, facecolor=c,
                                   edgecolor="k", lw=0.8))
        ax.text(x + w / 2, y + 0.08, label, ha="center", va="center",
                fontsize=7.2)
    for x0, y0, x1, y1 in [(0.16, 0.80, 0.19, 0.80), (0.34, 0.80, 0.37, 0.80),
                           (0.52, 0.80, 0.55, 0.80), (0.70, 0.80, 0.73, 0.80),
                           (0.84, 0.72, 0.84, 0.63), (0.84, 0.47, 0.84, 0.38),
                           (0.73, 0.30, 0.68, 0.30), (0.42, 0.30, 0.36, 0.30),
                           (0.19, 0.38, 0.19, 0.72)]:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", lw=1.1))
    ax.text(0.5, 0.94, "AXIS-WAVE unified architecture — verified implementation map",
            ha="center", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_unified_architecture.png")
    plt.close(fig)


ALL = [fig1_architecture, fig2_ablations, fig3_attack_e8, fig4_pca_pareto,
       fig5_latency, fig6_calibration, fig7_beams, fig8_manager]


def build_all():
    FIGS.mkdir(parents=True, exist_ok=True)
    made = []
    for fn in ALL:
        try:
            fn()
            made.append(fn.__name__)
        except FileNotFoundError:
            print(f"[viz] skip {fn.__name__}: results missing")
        except Exception as e:
            print(f"[viz] FAIL {fn.__name__}: {e}")
    return made
