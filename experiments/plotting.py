"""WSDM / SiHCAN-style multi-panel academic figures for FedDRL-RSMA experiments."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import matplotlib
import numpy as np

if "matplotlib.pyplot" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation

PROPOSED = "FedDRL-RSMA"
NOMA = "FedDRL-NOMA"
FULL_FL = "FedDRL-RSMA (full-model FL)"
CENTRALIZED = "Centralized DRL"
HEURISTIC = "Heuristic"
FIXED_TAUS = (1, 2, 4, 8, 16)
FIXED_METHODS = {tau: f"FedDRL-RSMA (fixed tau={tau})" for tau in FIXED_TAUS}

METHOD_ORDER = [
    PROPOSED,
    NOMA,
    FIXED_METHODS[1],
    FIXED_METHODS[2],
    FIXED_METHODS[4],
    FIXED_METHODS[8],
    FIXED_METHODS[16],
    FULL_FL,
    CENTRALIZED,
    HEURISTIC,
]

METHOD_STYLES = {
    PROPOSED: {
        "label": "FedDRL-RSMA",
        "short": "FedDRL-RSMA",
        "color": "#0b5563",
        "ls": "-",
        "lw": 2.2,
        "marker": "o",
        "hatch": "",
        "lw_bar": 1.0,
    },
    NOMA: {
        "label": "FedDRL-NOMA",
        "short": "FedDRL-NOMA",
        "color": "#d97706",
        "ls": "--",
        "lw": 1.4,
        "marker": "s",
        "hatch": "///",
        "lw_bar": 0.6,
    },
    FIXED_METHODS[1]: {
        "label": r"Fixed $\tau=1$",
        "short": r"Fixed $\tau$=1",
        "color": "#7c8b9c",
        "ls": ":",
        "lw": 1.2,
        "marker": "^",
        "hatch": "...",
        "lw_bar": 0.6,
    },
    FIXED_METHODS[2]: {
        "label": r"Fixed $\tau=2$",
        "short": r"Fixed $\tau$=2",
        "color": "#8c6bb1",
        "ls": ":",
        "lw": 1.2,
        "marker": "v",
        "hatch": "\\\\",
        "lw_bar": 0.6,
    },
    FIXED_METHODS[4]: {
        "label": r"Fixed $\tau=4$",
        "short": r"Fixed $\tau$=4",
        "color": "#4c78a8",
        "ls": "-.",
        "lw": 1.4,
        "marker": "D",
        "hatch": "xx",
        "lw_bar": 0.6,
    },
    FIXED_METHODS[8]: {
        "label": r"Fixed $\tau=8$",
        "short": r"Fixed $\tau$=8",
        "color": "#59a14f",
        "ls": ":",
        "lw": 1.2,
        "marker": "<",
        "hatch": "++",
        "lw_bar": 0.6,
    },
    FIXED_METHODS[16]: {
        "label": r"Fixed $\tau=16$",
        "short": r"Fixed $\tau$=16",
        "color": "#9c755f",
        "ls": ":",
        "lw": 1.2,
        "marker": ">",
        "hatch": "--",
        "lw_bar": 0.6,
    },
    FULL_FL: {
        "label": "Full-model FL",
        "short": "Full-model FL",
        "color": "#b07aa1",
        "ls": "--",
        "lw": 1.4,
        "marker": "P",
        "hatch": "//",
        "lw_bar": 0.6,
    },
    CENTRALIZED: {
        "label": "Centralized DRL",
        "short": "Centralized DRL",
        "color": "#3b3b3b",
        "ls": "--",
        "lw": 1.5,
        "marker": "X",
        "hatch": "\\\\",
        "lw_bar": 0.6,
    },
    HEURISTIC: {
        "label": "Heuristic",
        "short": "Heuristic",
        "color": "#8c8c8c",
        "ls": ":",
        "lw": 1.5,
        "marker": "*",
        "hatch": "oo",
        "lw_bar": 0.6,
    },
}

FALLBACK_COLORS = ["#4e79a7", "#e15759", "#76b7b2", "#edc948", "#b07aa1", "#ff9da7"]
FALLBACK_HATCHES = ["", "///", "xx", "..", "\\\\", "++"]
FALLBACK_MARKERS = ["o", "s", "^", "D", "v", "P"]

OPERATING_POINTS = [
    ("throughput", "Throughput"),
    ("energy", "Energy"),
    ("freshness", "Freshness"),
]

ROBUSTNESS_SCENARIOS = [
    ("default", "Default\n(K=8, 120 km/h)"),
    ("K6_v120", "K6_v120\n(K=6, 120 km/h)"),
    ("K12_v120", "K12_v120\n(K=12, 120 km/h)"),
    ("K8_v140", "K8_v140\n(K=8, 140 km/h)"),
    ("K12_v140", "K12_v140\n(K=12, 140 km/h)"),
]

ROBUSTNESS_METHODS = [PROPOSED, NOMA, FIXED_METHODS[4], CENTRALIZED, HEURISTIC]

RADAR_METHODS = [PROPOSED, NOMA, CENTRALIZED, HEURISTIC]

MAIN_BAR_METHODS = [
    PROPOSED, NOMA, FIXED_METHODS[1], FIXED_METHODS[4], FIXED_METHODS[16], CENTRALIZED, HEURISTIC,
]

METRIC_SPECS = {
    "utility": {"scale": 1.0, "label": "Weighted Utility", "nonneg": True},
    "SE": {"scale": 1.0, "label": "Sum SE (bps/Hz)", "nonneg": True},
    "EE": {"scale": 1.0e-6, "label": "Energy Efficiency (Mbit/J)", "nonneg": True},
    "mean_aoi": {"scale": 1.0, "label": "Mean uRLLC AoI (mini-slots)", "nonneg": True},
    "qos_viol_rate": {"scale": 100.0, "label": "QoS Violation Rate (%)", "nonneg": True},
    "total_comm_bytes": {"scale": 1.0e-6, "label": "Comm. Overhead (MB)", "nonneg": True},
    "n_aggregations": {"scale": 1.0, "label": "Number of Aggregations", "nonneg": True},
    "train_time_s": {"scale": 1.0, "label": "Training Time (s)", "nonneg": True},
}

CURVE_SPECS = [
    ("val_utility", "utility", "(a) Weighted Utility"),
    ("val_SE", "SE", "(b) Sum SE"),
    ("val_EE", "EE", "(c) Energy Efficiency"),
    ("val_mean_aoi", "mean_aoi", "(d) Mean uRLLC AoI"),
]

ACADEMIC_RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.45,
    "axes.axisbelow": True,
    "hatch.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
}


def _style_for(method: str) -> dict:
    if method in METHOD_STYLES:
        return METHOD_STYLES[method]
    idx = sum(ord(ch) for ch in method)
    return {
        "label": method,
        "short": method,
        "color": FALLBACK_COLORS[idx % len(FALLBACK_COLORS)],
        "ls": "--",
        "lw": 1.3,
        "marker": FALLBACK_MARKERS[idx % len(FALLBACK_MARKERS)],
        "hatch": FALLBACK_HATCHES[idx % len(FALLBACK_HATCHES)],
        "lw_bar": 0.6,
    }


def _finite_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _method_slug(method: str) -> str:
    return re.sub(r"[^a-z0-9_.-]", "-", method.strip().lower().replace(" ", "_"))


def _load_summary(cfg: dict, out_root: Path) -> Optional[dict]:
    summary_path = out_root / "summary" / "summary.json"
    if summary_path.is_file():
        try:
            return json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[plotting] could not read {summary_path}: {exc}; rebuilding summary")
    try:
        from experiments.evaluate import build_summary
    except ImportError:
        from evaluate import build_summary

    try:
        summary = build_summary(cfg, str(out_root))
    except Exception as exc:
        print(f"[plotting] failed to build summary from raw runs: {exc}")
        return None
    if not isinstance(summary, dict):
        return None
    if not summary.get("groups") and summary_path.is_file():
        try:
            return json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return summary


def _find_group(
    summary: dict,
    scenario: str,
    operating_point: str,
    fallback_ops: Iterable[str] = (),
) -> tuple[Optional[dict], Optional[str]]:
    groups = summary.get("groups") or {}
    for op in dict.fromkeys([operating_point, *fallback_ops]):
        key = f"{scenario}__{op}"
        grp = groups.get(key)
        if isinstance(grp, dict) and grp.get("methods"):
            return grp, op
        for candidate in groups.values():
            if (
                isinstance(candidate, dict)
                and candidate.get("scenario") == scenario
                and candidate.get("operating_point") == op
                and candidate.get("methods")
            ):
                return candidate, op
    return None, None


def _ordered_methods(groups: Iterable[Optional[dict]]) -> list[str]:
    seen = set()
    for grp in groups:
        if grp:
            seen.update((grp.get("methods") or {}).keys())
    known = [m for m in METHOD_ORDER if m in seen]
    extra = sorted(m for m in seen if m not in METHOD_STYLES)
    return known + extra


def _metric_stats(method_entry: dict, metric: str) -> tuple[float, float]:
    spec = METRIC_SPECS[metric]
    stats = (method_entry.get("metrics") or {}).get(metric) or {}
    mean = _finite_float(stats.get("mean"))
    ci = _finite_float(stats.get("ci95"))
    if ci is None:
        std = _finite_float(stats.get("std"))
        n = stats.get("n") or 0
        ci = 1.96 * std / math.sqrt(n) if (std is not None and n >= 2) else 0.0
    if mean is None:
        return math.nan, 0.0
    scale = spec["scale"]
    return mean * scale, abs(ci) * scale


def _legend_handle(method: str, label: Optional[str] = None, line: bool = False):
    st = _style_for(method)
    if line:
        return Line2D(
            [0],
            [0],
            color=st["color"],
            ls=st["ls"],
            lw=st["lw"],
            marker=st["marker"],
            markersize=4.0,
            label=label or st["label"],
        )
    return Patch(
        facecolor=st["color"],
        edgecolor="black",
        linewidth=st.get("lw_bar", 0.6),
        hatch=st["hatch"],
        label=label or st["label"],
    )


def _series_handle(label: str, color: str, hatch: str = "", linewidth: float = 0.6):
    return Patch(facecolor=color, edgecolor="black", linewidth=linewidth, hatch=hatch, label=label)


def _grouped_bar_panel(
    ax,
    categories: Sequence[str],
    series: Sequence[dict],
    nonneg: bool = True,
    rotation: float = 0.0,
    xlabel: Optional[str] = None,
    xtick_fontsize: float = 8.0,
):
    ax.grid(axis="x", visible=False)
    if not categories or not series:
        ax.text(0.5, 0.5, "No data available", transform=ax.transAxes, ha="center", va="center", color="#555555")
        return

    n_cat = len(categories)
    n_ser = len(series)
    x = np.arange(n_cat, dtype=float)
    bar_w = 0.46 if n_ser == 1 else min(0.80 / n_ser, 0.26)
    tops = []

    for s_idx, s in enumerate(series):
        offset = (s_idx - (n_ser - 1) / 2.0) * bar_w
        for c_idx in range(n_cat):
            val = _finite_float(s["values"][c_idx] if c_idx < len(s["values"]) else None)
            if val is None:
                continue
            ci = _finite_float(s["cis"][c_idx] if c_idx < len(s["cis"]) else None) or 0.0
            ci = abs(ci)
            lo = min(ci, max(val, 0.0)) if nonneg else ci
            ax.bar(
                x[c_idx] + offset,
                val,
                width=bar_w * 0.94,
                yerr=np.array([[lo], [ci]]),
                capsize=2.3,
                color=s["color"],
                edgecolor=s.get("edgecolor", "black"),
                linewidth=s.get("linewidth", 0.6),
                hatch=s.get("hatch", ""),
                error_kw={"elinewidth": 0.7, "capthick": 0.7, "ecolor": "#222222"},
                zorder=3,
            )
            tops.append(val + ci)

    ax.set_xticks(x)
    ax.set_xticklabels(
        categories,
        rotation=rotation,
        ha="right" if rotation else "center",
        rotation_mode="anchor" if rotation else "default",
        fontsize=xtick_fontsize,
    )
    ax.set_xlim(-0.6, n_cat - 0.4)
    if tops:
        top = max(tops)
        ax.set_ylim(0.0 if nonneg else None, top * 1.16 if top > 0 else 1.0)
    if xlabel:
        ax.set_xlabel(xlabel)


def _finalize_figure(
    fig,
    axes: Sequence,
    captions: Sequence[str],
    handles: Sequence = (),
    labels: Sequence[str] = (),
    ncols: int = 4,
    bottom: float = 0.13,
    h_pad: float = 3.0,
    w_pad: float = 1.6,
    nrows: int = 1,
):
    axes = list(np.asarray(axes, dtype=object).ravel())
    leg = None
    if handles and labels:
        leg = fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncols=min(ncols, len(labels)),
            frameon=False,
            fontsize=8.5,
            columnspacing=1.3,
            handlelength=1.8,
            handletextpad=0.5,
        )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    top = 1.0
    if leg is not None:
        leg_h = leg.get_window_extent(renderer=renderer).height / fig.bbox.height
        top = max(0.55, 1.0 - leg_h - 0.022)

    fig.tight_layout(rect=(0.0, bottom, 1.0, top), h_pad=h_pad, w_pad=w_pad)
    fig.canvas.draw()

    caption_artists = []
    for ax, caption in zip(axes, captions):
        if not caption:
            continue
        ax_bbox = ax.get_window_extent(renderer=renderer)
        min_y = ax_bbox.y0
        if ax.xaxis.label.get_text():
            min_y = min(min_y, ax.xaxis.label.get_window_extent(renderer=renderer).y0)
        for lbl in ax.get_xticklabels():
            if lbl.get_visible() and lbl.get_text():
                min_y = min(min_y, lbl.get_window_extent(renderer=renderer).y0)
        y_frac = (min_y - ax_bbox.y0) / max(ax_bbox.height, 1.0)
        transform = ax.transAxes + ScaledTranslation(0.0, -6.5 / 72.0, fig.dpi_scale_trans)
        artist = ax.text(
            0.5,
            y_frac,
            caption,
            transform=transform,
            ha="center",
            va="top",
            fontsize=10.0,
            fontweight="bold",
        )
        caption_artists.append((artist, ax))

    if caption_artists and nrows > 1:
        fig.canvas.draw()
        per_row = max(1, math.ceil(len(axes) / nrows))
        top_row_bottom = min(
            (artist.get_window_extent(renderer=renderer).y0 for artist, _ in caption_artists[:per_row]),
            default=0.0,
        )
        bottom_row_top = max(ax.get_window_extent(renderer=renderer).y1 for ax in axes[per_row:])
        if top_row_bottom < bottom_row_top + 4.0:
            fig.tight_layout(rect=(0.0, bottom, 1.0, top), h_pad=h_pad + 1.2, w_pad=w_pad)


def _save_figure(fig, fig_dir: Path, stem: str) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in ("pdf", "png"):
        path = fig_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.05)
        written.append(str(path))
    plt.close(fig)
    return written


def plot_fig1_convergence(summary: dict, cfg: dict, fig_dir: Path) -> list[str]:
    grp, _ = _find_group(summary, "default", "throughput")
    if grp is None:
        print("[plotting] fig1_convergence: missing default__throughput group; skipping")
        return []
    methods = grp["methods"]
    fig, axes = plt.subplots(1, 4, figsize=(13.8, 3.15))
    handles, labels = [], []
    plotted_any = False

    for ax, (curve_key, metric_key, caption) in zip(axes, CURVE_SPECS):
        spec = METRIC_SPECS[metric_key]
        ax.grid(axis="x", visible=False)
        for m_idx, method in enumerate(
            [PROPOSED, NOMA, FIXED_METHODS[1], FIXED_METHODS[4], FIXED_METHODS[16], CENTRALIZED]
        ):
            entry = methods.get(method)
            if not entry:
                continue
            curves = entry.get("curves") or {}
            curve = curves.get(curve_key) or {}
            raw_mean = curve.get("mean") or []
            raw_ci = curve.get("ci95") or []
            mean = np.array([_finite_float(v) if _finite_float(v) is not None else np.nan for v in raw_mean], dtype=float)
            if mean.size == 0 or not np.any(np.isfinite(mean)):
                continue
            ci = np.array(
                [abs(_finite_float(v) or 0.0) if i < len(raw_ci) else 0.0 for i, v in enumerate(raw_ci)],
                dtype=float,
            )
            if ci.size != mean.size:
                ci = np.zeros_like(mean)
            if not np.all(np.isfinite(ci)):
                ci = np.nan_to_num(ci, nan=0.0)
            rounds = curves.get("rounds")
            if rounds and len(rounds) == mean.size:
                x = np.asarray(rounds, dtype=float)
            else:
                x = np.arange(mean.size, dtype=float)

            st = _style_for(method)
            scale = spec["scale"]
            y = mean * scale
            y_ci = ci * scale
            markevery = max(1, x.size // 7)
            (line,) = ax.plot(
                x,
                y,
                color=st["color"],
                ls=st["ls"],
                lw=st["lw"],
                marker=st["marker"],
                markersize=3.8,
                markevery=markevery,
                zorder=4 if method == PROPOSED else 3,
                label=st["label"],
            )
            lo = np.maximum(0.0, y - y_ci) if spec["nonneg"] else y - y_ci
            ax.fill_between(x, lo, y + y_ci, color=st["color"], alpha=0.15, linewidth=0, zorder=2)
            if ax is axes[0]:
                handles.append(_legend_handle(method, line=True))
                labels.append(st["label"])
            plotted_any = True
        ax.set_xlabel("Federation Round")
        ax.set_ylabel(spec["label"])
        if ax.lines:
            x_max = max(float(line.get_xdata()[-1]) for line in ax.lines if len(line.get_xdata()) > 0)
            ax.set_xlim(0.0, x_max)
        else:
            ax.set_xlim(left=0.0)
        ax.margins(y=0.14)

    if not plotted_any:
        print("[plotting] fig1_convergence: no validation curves found; skipping")
        plt.close(fig)
        return []

    _finalize_figure(fig, axes, [c[2] for c in CURVE_SPECS], handles, labels, ncols=6, bottom=0.17)
    return _save_figure(fig, fig_dir, "fig1_convergence")


def plot_fig2_main_bars(summary: dict, cfg: dict, fig_dir: Path) -> list[str]:
    groups = {}
    for op, op_label in OPERATING_POINTS:
        grp, _ = _find_group(summary, "default", op)
        if grp is not None:
            groups[op] = (op_label, grp)
        else:
            print(f"[plotting] fig2_main_bars: missing default__{op}; omitting that operating point")
    if not groups:
        print("[plotting] fig2_main_bars: no default operating-point groups found; skipping")
        return []

    present = {m for _, grp in groups.values() for m in grp["methods"]}
    methods = [m for m in MAIN_BAR_METHODS if m in present] or _ordered_methods([grp for _, grp in groups.values()])
    if not methods:
        print("[plotting] fig2_main_bars: no methods found; skipping")
        return []

    op_colors = {"throughput": "#2c6e8a", "energy": "#d97706", "freshness": "#4c8c4a"}
    op_hatches = {"throughput": "", "energy": "///", "freshness": "xx"}
    panels = [
        ("SE", "(a) Sum SE"),
        ("EE", "(b) Energy Efficiency"),
        ("mean_aoi", "(c) Mean uRLLC AoI"),
        ("qos_viol_rate", "(d) QoS Violation Rate"),
    ]
    categories = [_style_for(m)["short"] for m in methods]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.3))

    for ax, (metric, caption) in zip(axes.ravel(), panels):
        series = []
        for op, (op_label, grp) in groups.items():
            entries = [grp["methods"].get(m, {}) for m in methods]
            stats = [_metric_stats(e, metric) for e in entries]
            series.append({
                "label": op_label,
                "values": [s[0] for s in stats],
                "cis": [s[1] for s in stats],
                "color": op_colors[op],
                "hatch": op_hatches[op],
            })
        _grouped_bar_panel(ax, categories, series, nonneg=True, rotation=30, xtick_fontsize=8.0)
        ax.set_ylabel(METRIC_SPECS[metric]["label"])

    handles = [_series_handle(lbl, op_colors[op], op_hatches[op]) for op, (lbl, _) in groups.items()]
    labels = [lbl for lbl, _ in groups.values()]
    _finalize_figure(
        fig, axes.ravel(), [p[1] for p in panels], handles, labels, ncols=len(labels), bottom=0.15, nrows=2
    )
    return _save_figure(fig, fig_dir, "fig2_main_bars")


def plot_fig3_ablation_sensitivity(summary: dict, cfg: dict, fig_dir: Path) -> list[str]:
    grp, _ = _find_group(summary, "default", "throughput")
    if grp is None:
        print("[plotting] fig3_ablation_sensitivity: missing default__throughput group; skipping")
        return []
    methods = grp["methods"]

    ablations = [
        (PROPOSED, "Proposed\n(Meta-DQN)"),
        (FIXED_METHODS[4], "w/o Meta-DQN\n(Fixed $\\tau$=4)"),
        (NOMA, "w/o RSMA\n(NOMA)"),
        (FULL_FL, "w/ Full-\nModel FL"),
        (CENTRALIZED, "Centralized\nDRL"),
    ]
    ablations = [(m, lbl) for m, lbl in ablations if m in methods]

    sweep = [(FIXED_METHODS[tau], str(tau), tau) for tau in FIXED_TAUS]
    sweep.append((PROPOSED, "Meta-DQN\n(Adaptive)", None))
    sweep = [(m, lbl, tau) for m, lbl, tau in sweep if m in methods]

    if not ablations and not sweep:
        print("[plotting] fig3_ablation_sensitivity: no ablation or fixed-tau methods found; skipping")
        return []

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.9))

    se_stats = [_metric_stats(methods[m], "SE") for m, _ in ablations]
    aoi_stats = [_metric_stats(methods[m], "mean_aoi") for m, _ in ablations]
    ab_series = [
        {
            "label": "Sum SE",
            "values": [s[0] for s in se_stats],
            "cis": [s[1] for s in se_stats],
            "color": "#2c6e8a",
            "hatch": "",
        },
        {
            "label": "Mean uRLLC AoI",
            "values": [s[0] for s in aoi_stats],
            "cis": [s[1] for s in aoi_stats],
            "color": "#d97706",
            "hatch": "///",
        },
    ]
    _grouped_bar_panel(axes[0, 0], [lbl for _, lbl in ablations], ab_series, nonneg=True, xtick_fontsize=8.0)
    axes[0, 0].set_ylabel("Sum SE (bps/Hz) / Mean AoI (mini-slots)")

    sweep_metrics = [
        ("utility", "(b) Utility vs. Aggregation Interval"),
        ("total_comm_bytes", "(c) Communication Overhead"),
        ("n_aggregations", "(d) Number of Aggregations"),
    ]
    for ax, (metric, _) in zip([axes[0, 1], axes[1, 0], axes[1, 1]], sweep_metrics):
        ax.grid(axis="x", visible=False)
        values, cis, cats = [], [], []
        for m, lbl, tau in sweep:
            val, ci = _metric_stats(methods[m], metric)
            values.append(val)
            cis.append(ci)
            cats.append(lbl)
        if not cats:
            ax.text(0.5, 0.5, "No data available", transform=ax.transAxes, ha="center", va="center", color="#555555")
            continue
        x = np.arange(len(cats), dtype=float)
        tops = []
        for i, (m, _, tau) in enumerate(sweep):
            val, ci = values[i], abs(cis[i])
            if not math.isfinite(val):
                continue
            is_adaptive = tau is None
            color = "#0b5563" if is_adaptive else "#6f8faf"
            hatch = "" if is_adaptive else "///"
            lw = 1.1 if is_adaptive else 0.6
            lo = min(ci, max(val, 0.0))
            ax.bar(
                x[i],
                val,
                width=0.62,
                yerr=np.array([[lo], [ci]]),
                capsize=3.0,
                color=color,
                edgecolor="black",
                linewidth=lw,
                hatch=hatch,
                error_kw={"elinewidth": 0.75, "capthick": 0.75, "ecolor": "#222222"},
                zorder=3,
            )
            tops.append(val + ci)
        if any(tau is None for _, _, tau in sweep) and sum(tau is not None for _, _, tau in sweep) > 0:
            ax.axvline(len(cats) - 1.5, color="#666666", ls="--", lw=0.8, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(cats, fontsize=8.5)
        for tick, (_, _, tau) in zip(ax.get_xticklabels(), sweep):
            if tau is None:
                tick.set_fontweight("bold")
        ax.set_xlim(-0.6, len(cats) - 0.4)
        if tops and max(tops) > 0:
            ax.set_ylim(0.0, max(tops) * 1.16)
        else:
            ax.set_ylim(0.0, 1.0)
        ax.set_xlabel(r"Fixed $\tau$   |   Adaptive Aggregation")
        ax.set_ylabel(METRIC_SPECS[metric]["label"])

    handles = [
        _series_handle("Sum SE", "#2c6e8a", ""),
        _series_handle("Mean uRLLC AoI", "#d97706", "///"),
        _series_handle(r"Fixed $\tau$ Sweep", "#6f8faf", "///"),
        Patch(facecolor="#0b5563", edgecolor="black", linewidth=1.0, label="Meta-DQN (Adaptive)"),
    ]
    captions = [
        "(a) Ablation Study",
        "(b) Utility vs. Aggregation Interval",
        "(c) Communication Overhead",
        "(d) Number of Aggregations",
    ]
    _finalize_figure(
        fig, axes.ravel(), captions, handles, [h.get_label() for h in handles], ncols=4, bottom=0.12, nrows=2
    )
    return _save_figure(fig, fig_dir, "fig3_ablation_sensitivity")


def plot_fig4_robustness(summary: dict, cfg: dict, fig_dir: Path) -> list[str]:
    scenario_groups = []
    for sc_name, sc_label in ROBUSTNESS_SCENARIOS:
        grp, used_op = _find_group(summary, sc_name, "freshness", fallback_ops=("throughput",))
        if grp is None:
            print(f"[plotting] fig4_robustness: no data for scenario '{sc_name}'; omitting")
            continue
        if used_op != "freshness":
            print(f"[plotting] fig4_robustness: '{sc_name}' using '{used_op}' operating point (freshness missing)")
        scenario_groups.append((sc_name, sc_label, grp, used_op))

    if not scenario_groups:
        print("[plotting] fig4_robustness: no scenario groups found; skipping")
        return []

    present_methods = [m for m in ROBUSTNESS_METHODS if any(m in g["methods"] for _, _, g, _ in scenario_groups)]
    if not present_methods:
        print("[plotting] fig4_robustness: none of the robustness methods found; skipping")
        return []

    categories = [lbl for _, lbl, _, _ in scenario_groups]
    panels = [
        ("utility", "(a) Weighted Utility"),
        ("SE", "(b) Sum SE"),
        ("EE", "(c) Energy Efficiency"),
        ("mean_aoi", "(d) Mean uRLLC AoI"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.0))

    for ax, (metric, _) in zip(axes.ravel(), panels):
        series = []
        for m in present_methods:
            st = _style_for(m)
            stats = [_metric_stats(grp["methods"].get(m, {}), metric) for _, _, grp, _ in scenario_groups]
            series.append({
                "label": st["label"],
                "values": [s[0] for s in stats],
                "cis": [s[1] for s in stats],
                "color": st["color"],
                "hatch": st["hatch"],
                "linewidth": st.get("lw_bar", 0.6),
            })
        _grouped_bar_panel(ax, categories, series, nonneg=True, xtick_fontsize=8.2)
        ax.set_ylabel(METRIC_SPECS[metric]["label"])

    handles = [_legend_handle(m) for m in present_methods]
    labels = [_style_for(m)["label"] for m in present_methods]
    _finalize_figure(
        fig, axes.ravel(), [p[1] for p in panels], handles, labels, ncols=len(labels), bottom=0.10, nrows=2
    )
    return _save_figure(fig, fig_dir, "fig4_robustness")


def _normalize_values(values: np.ndarray, higher_better: bool = True) -> np.ndarray:
    out = np.zeros_like(values, dtype=float)
    finite = np.isfinite(values)
    if not np.any(finite):
        return out
    lo = float(np.min(values[finite]))
    hi = float(np.max(values[finite]))
    if hi - lo < 1e-12:
        out[finite] = 0.5
    elif higher_better:
        out[finite] = (values[finite] - lo) / (hi - lo)
    else:
        out[finite] = (hi - values[finite]) / (hi - lo)
    return out


def plot_fig5_operating_points_radar(summary: dict, cfg: dict, fig_dir: Path) -> list[str]:
    radar_grp, radar_op = _find_group(summary, "default", "throughput", fallback_ops=("freshness", "energy"))
    op_groups = {}
    for op, op_label in OPERATING_POINTS:
        grp, _ = _find_group(summary, "default", op)
        if grp is not None:
            op_groups[op] = (op_label, grp)

    if radar_grp is None and not op_groups:
        print("[plotting] fig5_operating_points_radar: no default scenario data found; skipping")
        return []
    if radar_grp is None:
        radar_op = next(iter(op_groups))
        radar_grp = op_groups[radar_op][1]

    fig = plt.figure(figsize=(13.6, 4.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.0, 1.0])
    ax_radar = fig.add_subplot(gs[0, 0], polar=True)
    ax_se = fig.add_subplot(gs[0, 1])
    ax_aoi = fig.add_subplot(gs[0, 2])
    axes = [ax_radar, ax_se, ax_aoi]

    radar_methods = [m for m in RADAR_METHODS if m in radar_grp["methods"]]
    all_methods = _ordered_methods([radar_grp])
    axis_defs = [
        ("SE", True, "SE"),
        ("EE", True, "EE"),
        ("mean_aoi", False, "Freshness"),
        ("qos_viol_rate", False, "Reliability"),
        ("total_comm_bytes", False, "Comm.\nEfficiency"),
    ]
    norm_table = {}
    for metric, higher_better, _ in axis_defs:
        raw = np.array([_metric_stats(radar_grp["methods"][m], metric)[0] for m in all_methods], dtype=float)
        norm_table[metric] = dict(zip(all_methods, _normalize_values(raw, higher_better=higher_better)))

    n_axes = len(axis_defs)
    angles = np.linspace(0.0, 2.0 * np.pi, n_axes, endpoint=False)
    angles_closed = np.concatenate([angles, [angles[0]]])
    ax_radar.grid(True, linestyle="-", linewidth=0.5, alpha=0.5)
    ax_radar.set_theta_offset(np.pi / 2.0)
    ax_radar.set_theta_direction(-1)
    ax_radar.set_xticks(angles)
    ax_radar.set_xticklabels([lbl for _, _, lbl in axis_defs], fontsize=8.5)
    for lbl, ang in zip(ax_radar.get_xticklabels(), angles):
        display_deg = (90.0 - math.degrees(ang)) % 360.0
        if 90.0 < display_deg < 270.0:
            lbl.set_ha("right")
        elif display_deg < 90.0 or display_deg > 270.0:
            lbl.set_ha("left")
        else:
            lbl.set_ha("center")
    ax_radar.tick_params(axis="x", pad=6)
    ax_radar.set_ylim(0.0, 1.05)
    ax_radar.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_radar.set_yticklabels(
        ["0.25", "0.50", "0.75", "1.00"],
        fontsize=6.8,
        color="#444444",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.4},
    )
    ax_radar.set_rlabel_position(90)

    for m in radar_methods:
        st = _style_for(m)
        vals = [float(norm_table[metric].get(m, 0.0)) for metric, _, _ in axis_defs]
        vals_closed = vals + [vals[0]]
        ax_radar.plot(
            angles_closed,
            vals_closed,
            color=st["color"],
            ls=st["ls"],
            lw=st["lw"],
            marker=st["marker"],
            markersize=3.8,
            label=st["label"],
        )
        ax_radar.fill(angles_closed, vals_closed, color=st["color"], alpha=0.10, linewidth=0)

    bar_methods = [m for m in RADAR_METHODS if any(m in grp["methods"] for _, grp in op_groups.values())]
    if not bar_methods:
        bar_methods = _ordered_methods([grp for _, grp in op_groups.values()])[:5]
    categories = [lbl for _, (lbl, _) in op_groups.items()]

    for ax, metric in [(ax_se, "SE"), (ax_aoi, "mean_aoi")]:
        series = []
        for m in bar_methods:
            st = _style_for(m)
            stats = [_metric_stats(grp["methods"].get(m, {}), metric) for _, grp in op_groups.values()]
            series.append({
                "label": st["label"],
                "values": [s[0] for s in stats],
                "cis": [s[1] for s in stats],
                "color": st["color"],
                "hatch": st["hatch"],
                "linewidth": st.get("lw_bar", 0.6),
            })
        _grouped_bar_panel(ax, categories, series, nonneg=True, xtick_fontsize=8.5)
        ax.set_ylabel(METRIC_SPECS[metric]["label"])

    legend_methods = radar_methods or bar_methods
    handles = [_legend_handle(m) for m in legend_methods]
    labels = [_style_for(m)["label"] for m in legend_methods]
    op_title = radar_op.capitalize() if radar_op else "Throughput"
    captions = [
        f"(a) Normalized Multi-Metric Profile ({op_title})",
        "(b) Sum SE across Operating Points",
        "(c) Mean uRLLC AoI across Operating Points",
    ]
    _finalize_figure(fig, axes, captions, handles, labels, ncols=len(labels), bottom=0.17)
    return _save_figure(fig, fig_dir, "fig5_operating_points_radar")


def _load_policy_diagnostics(out_root: Path) -> tuple[Optional[dict], Optional[Path]]:
    diag_dir = out_root / "diagnostics"
    if not diag_dir.is_dir():
        return None, None
    candidates = []
    for path in sorted(diag_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[plotting] skipping unreadable diagnostics file {path.name}: {exc}")
            continue
        if not isinstance(data, dict) or not data.get("rollout"):
            continue
        parts = path.stem.split("__")
        file_scenario = parts[0] if len(parts) >= 4 else None
        file_op = parts[1] if len(parts) >= 4 else None
        file_slug = parts[2] if len(parts) >= 4 else ""
        file_seed = None
        if len(parts) >= 4 and parts[3].startswith("s") and parts[3][1:].isdigit():
            file_seed = int(parts[3][1:])

        scenario = data.get("scenario") or file_scenario or ""
        weights = data.get("weights") or []
        is_throughput = (
            len(weights) == 3 and all(abs(float(w) - ref) < 1e-3 for w, ref in zip(weights, (0.5, 0.2, 0.3)))
            if weights
            else file_op == "throughput"
        )
        slug = _method_slug(PROPOSED)
        compact_slug = re.sub(r"[^a-z0-9]", "", slug)
        compact_file_slug = re.sub(r"[^a-z0-9]", "", file_slug)
        score = 0.0
        score += 100.0 if scenario == "default" else 0.0
        if file_slug == slug or (compact_file_slug and compact_file_slug == compact_slug):
            score += 50.0
        elif not file_slug:
            score += 20.0
        score += 30.0 if is_throughput else 0.0
        if file_seed is not None:
            score += 10.0 if file_seed == 42 else -file_seed * 1e-3
        candidates.append((score, path, data))

    if not candidates:
        return None, None
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, best_path, best_data = candidates[0]
    return best_data, best_path


def _plot_schedule_heatmap(ax, rollout: list, n_urllc: int, max_slots: int = 24):
    records = rollout[:max_slots]
    sched = [np.asarray(rec.get("schedule", []), dtype=int) for rec in records]
    sched = [s for s in sched if s.ndim == 2 and s.size > 0]
    if not sched:
        ax.text(0.5, 0.5, "No schedule data", transform=ax.transAxes, ha="center", va="center")
        ax.grid(False)
        return
    n_slots = len(sched)
    n_rb = max(s.shape[0] for s in sched)
    code = np.zeros((n_slots, n_rb), dtype=int)
    labels = [["" for _ in range(n_rb)] for _ in range(n_slots)]
    for t, s in enumerate(sched):
        for b in range(min(n_rb, s.shape[0])):
            users = [int(k) for k in np.flatnonzero(s[b] > 0)]
            if not users:
                code[t, b] = 0
                continue
            has_u = any(k < n_urllc for k in users)
            has_e = any(k >= n_urllc for k in users)
            code[t, b] = 3 if (has_u and has_e) else (1 if has_u else 2)
            labels[t][b] = ",".join(str(k) for k in users)

    cmap = ListedColormap(["#f2f2f2", "#6baed6", "#fd8d3c", "#0b5563"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    ax.grid(False)
    im = ax.imshow(code, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    for t in range(n_slots):
        for b in range(n_rb):
            if labels[t][b]:
                txt_color = "white" if code[t, b] == 3 else "black"
                ax.text(b, t, labels[t][b], ha="center", va="center", fontsize=6.2, color=txt_color)

    ax.set_xticks(np.arange(n_rb))
    ax.set_xticklabels([f"RB {b}" for b in range(n_rb)], fontsize=8.0)
    y_ticks = sorted(set(list(range(0, n_slots, 4)) + [n_slots - 1]))
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([str(t) for t in y_ticks], fontsize=8.0)
    ax.tick_params(axis="both", direction="out", length=2.5)
    ax.set_xlabel("Resource Block")
    ax.set_ylabel("Mini-slot")
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04, ticks=[0, 1, 2, 3])
    cbar.ax.set_yticklabels(["Idle", "uRLLC", "eMBB", "Mixed"], fontsize=7.5)
    cbar.outline.set_linewidth(0.6)


def _plot_power_heatmap(ax, rollout: list, max_slots: int = 24):
    mats = []
    for rec in rollout[:max_slots]:
        arr = np.asarray(rec.get("stream_power_w", []), dtype=float)
        if arr.ndim == 2 and arr.size > 0:
            mats.append(arr)
    if not mats:
        ax.text(0.5, 0.5, "No stream-power data", transform=ax.transAxes, ha="center", va="center")
        ax.grid(False)
        return
    n_cols = min(m.shape[1] for m in mats)
    n_rows = min(m.shape[0] for m in mats)
    mean_mw = np.mean([m[:n_rows, :n_cols] for m in mats], axis=0) * 1.0e3
    n_rb, n_streams = mean_mw.shape
    n_veh = max(0, n_streams - 1)

    ax.grid(False)
    im = ax.imshow(mean_mw, cmap="YlGnBu", aspect="auto", interpolation="nearest")
    for b in range(n_rb):
        for s in range(n_streams):
            val = mean_mw[b, s]
            r, g, bl, _ = im.cmap(im.norm(val))
            luminance = 0.299 * r + 0.587 * g + 0.114 * bl
            ax.text(
                s,
                b,
                f"{val:.1f}",
                ha="center",
                va="center",
                fontsize=7.2,
                color="white" if luminance < 0.55 else "black",
            )
    ax.set_xticks(np.arange(n_streams))
    ax.set_xticklabels(["Common"] + [f"V{k}" for k in range(n_veh)], fontsize=8.0)
    ax.set_yticks(np.arange(n_rb))
    ax.set_yticklabels([f"RB {b}" for b in range(n_rb)], fontsize=8.0)
    ax.tick_params(axis="both", direction="out", length=2.5)
    ax.set_xlabel(r"Stream (Common / Private Vehicle $k$)")
    ax.set_ylabel("Resource Block")
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Mean Radiated Power (mW)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.outline.set_linewidth(0.6)


def _plot_aoi_trace(ax, rollout: list, n_urllc: int, cfg: dict):
    aoi_mat = []
    ts = []
    mean_aoi = []
    for idx, rec in enumerate(rollout):
        aoi = rec.get("aoi") or []
        if len(aoi) < n_urllc or n_urllc <= 0:
            continue
        ts.append(_finite_float(rec.get("t")) if _finite_float(rec.get("t")) is not None else idx)
        aoi_mat.append([float(aoi[k]) for k in range(n_urllc)])
        ma = _finite_float(rec.get("mean_aoi"))
        mean_aoi.append(ma if ma is not None else float(np.mean(aoi_mat[-1])))

    if not ts:
        ax.text(0.5, 0.5, "No AoI trace data", transform=ax.transAxes, ha="center", va="center")
        return

    t_arr = np.asarray(ts, dtype=float)
    aoi_arr = np.asarray(aoi_mat, dtype=float)
    palette = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#eeca3b", "#72b7b2"]
    for k in range(n_urllc):
        ax.plot(
            t_arr,
            aoi_arr[:, k],
            color=palette[k % len(palette)],
            lw=1.0,
            marker="o",
            markersize=2.4,
            alpha=0.9,
            label=f"Vehicle {k}",
        )
    ax.step(
        t_arr,
        np.asarray(mean_aoi, dtype=float),
        where="post",
        color="black",
        ls="--",
        lw=1.7,
        label="Mean uRLLC AoI",
        zorder=5,
    )

    steps_per_ep = ((cfg or {}).get("training") or {}).get("steps_per_episode")
    if isinstance(steps_per_ep, (int, float)) and steps_per_ep > 0 and len(t_arr) > steps_per_ep:
        for boundary in np.arange(steps_per_ep, len(t_arr), steps_per_ep):
            ax.axvline(boundary - 0.5, color="#777777", ls=":", lw=0.8, zorder=1)

    ax.set_xlabel("Mini-slot")
    ax.set_ylabel("AoI (mini-slots)")
    ax.set_xlim(t_arr[0], t_arr[-1])
    ax.set_ylim(bottom=0.0)
    ax.margins(y=0.12)
    ax.legend(loc="upper right", ncol=3, fontsize=7.3, frameon=True, framealpha=0.88, edgecolor="#cccccc")


def _plot_meta_trace(ax, meta_trace: list, cfg: dict):
    if not meta_trace:
        ax.text(
            0.5,
            0.5,
            "Meta-DQN trace unavailable\n(non-adaptive or missing history)",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9.0,
            color="#555555",
        )
        return

    rounds, taus, drift_th, drift_psi, agg_rounds, agg_taus = [], [], [], [], [], []
    for i, rec in enumerate(meta_trace):
        r = _finite_float(rec.get("round"))
        r = int(r) if r is not None else i
        tau = _finite_float(rec.get("tau"))
        rounds.append(r)
        taus.append(tau)
        d_th = _finite_float(rec.get("drift_theta"))
        d_psi = _finite_float(rec.get("drift_psi"))
        drift_th.append(d_th if d_th is not None else np.nan)
        drift_psi.append(d_psi if d_psi is not None else np.nan)
        if rec.get("aggregated"):
            agg_rounds.append(r)
            agg_taus.append(tau)

    valid_rounds = [r for r, t in zip(rounds, taus) if t is not None]
    if not valid_rounds:
        ax.text(0.5, 0.5, "No aggregation-interval data", transform=ax.transAxes, ha="center", va="center")
        return

    meta_cfg = ((cfg or {}).get("agents") or {}).get("meta_dqn") or {}
    c_d = _finite_float(meta_cfg.get("drift_normalization")) or 1.0e-3

    def _norm_drift(arr):
        out = []
        finite = [v for v in arr if math.isfinite(v)]
        scale = float(np.percentile(finite, 95)) if finite else 1.0
        for v in arr:
            if not math.isfinite(v):
                out.append(np.nan)
            elif v >= 0:
                out.append(v / (v + c_d) if c_d > 0 else 1.0)
            else:
                out.append(v / (abs(v) + max(scale, 1e-12)))
        return np.asarray(out, dtype=float)

    th_norm = _norm_drift(drift_th)
    psi_norm = _norm_drift(drift_psi)

    r_arr = np.asarray(rounds, dtype=float)
    tau_arr = np.asarray([t if t is not None else np.nan for t in taus], dtype=float)
    ax.grid(axis="x", visible=False)
    ax.step(r_arr, tau_arr, where="post", color="#0b5563", lw=2.0, label=r"Interval $\tau$ (left)", zorder=4)
    if agg_rounds:
        ax.scatter(
            agg_rounds,
            [t if t is not None else np.nan for t in agg_taus],
            marker="v",
            s=24,
            color="#d97706",
            edgecolor="black",
            linewidth=0.4,
            zorder=6,
            label="Aggregation",
        )
    ax.set_xlabel("Federation Round")
    ax.set_ylabel(r"Aggregation Interval $\tau$ (rounds)")
    ax.set_yticks([1, 2, 4, 8, 16])
    ax.set_ylim(0.4, 18.0)
    ax.set_xlim(left=min(valid_rounds))

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(r_arr, th_norm, color="#d97706", ls="--", lw=1.2, label="Actor drift (right)", zorder=3)
    ax2.plot(r_arr, psi_norm, color="#6a51a3", ls=":", lw=1.3, label="DQN drift (right)", zorder=3)
    ax2.set_ylabel("Normalized Drift")
    ax2.set_ylim(0.0, 1.08)
    ax2.tick_params(axis="y", labelsize=8.5)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=7.3, frameon=True, framealpha=0.88, edgecolor="#cccccc")


def plot_fig6_policy_heatmaps(summary: dict, cfg: dict, fig_dir: Path, out_root: Path) -> list[str]:
    data, path = _load_policy_diagnostics(out_root)
    if data is None or path is None:
        print(f"[plotting] fig6_policy_heatmaps: no rollout diagnostics found in {out_root / 'diagnostics'}; skipping")
        return []

    rollout = data.get("rollout") or []
    meta_trace = data.get("meta_trace") or []
    n_urllc = int(data.get("n_urllc") or max(1, len(rollout[0].get("aoi", [1, 2])) // 2))
    print(f"[plotting] fig6_policy_heatmaps: using diagnostics {path.name} (scenario={data.get('scenario')})")

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.7))
    _plot_schedule_heatmap(axes[0, 0], rollout, n_urllc, max_slots=24)
    _plot_power_heatmap(axes[0, 1], rollout, max_slots=24)
    _plot_aoi_trace(axes[1, 0], rollout, n_urllc, cfg)
    _plot_meta_trace(axes[1, 1], meta_trace, cfg)

    captions = [
        "(a) RB Scheduling Heatmap (first 24 mini-slots)",
        "(b) Radiated Stream Power (mean mW)",
        "(c) Per-Vehicle uRLLC AoI Trace",
        "(d) Adaptive Aggregation Interval and Drift",
    ]
    _finalize_figure(fig, axes, captions, bottom=0.09, h_pad=3.2, w_pad=1.8, nrows=2)
    return _save_figure(fig, fig_dir, "fig6_policy_heatmaps")


ASTAR_CONTROLLERS = [
    ("FedDRL-RSMA", "Paper (greedy DQN)", "#0b5563"),
    ("FedDRL-RSMA (A*)", "A*", "#d97706"),
    ("FedDRL-RSMA (A*+belief)", "A* + belief", "#2c6e8a"),
    ("FedDRL-RSMA (A*, d=2)", "A*, d = 2", "#7a5195"),
    ("FedDRL-RSMA (managed)", "Dynamic manager", "#b03a48"),
]


def plot_fig7_astar_comparison(summary: dict, cfg: dict, fig_dir: Path) -> list[str]:
    """2x2 grouped bars: paper result vs. A* controllers (mean +/- 95% CI)."""
    ops = [("throughput", "Throughput"), ("energy", "Energy"), ("freshness", "Freshness")]
    groups = {}
    for op, _ in ops:
        grp, _ = _find_group(summary, "default", op)
        groups[op] = grp
    present = [c for c in ASTAR_CONTROLLERS if any(c[0] in (groups[op]["methods"] if groups[op] else {}) for op, _ in ops)]
    if not present:
        print("[plotting] fig7_astar_comparison: no A* controller data; skipping")
        return []

    panels = [
        ("utility", "Weighted Utility", 1.0, True),
        ("mean_aoi", "Mean uRLLC AoI (mini-slots)", 1.0, False),
        ("SE", "Sum SE (bps/Hz)", 1.0, True),
        ("decision_ms_mean", "Decision Latency (ms/slot)", 1.0, True),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.6))
    axes = axes.ravel()
    x = np.arange(len(ops))
    width = 0.8 / max(len(present), 1)
    for ax, (met, label, scale, higher) in zip(axes, panels):
        for i, (method, name, color) in enumerate(present):
            means, cis = [], []
            for op, _ in ops:
                st = (groups[op]["methods"].get(method, {}).get("metrics", {}) or {}).get(met, {})
                means.append(st.get("mean", np.nan) * scale)
                cis.append(st.get("ci95", 0.0) * scale)
            ax.bar(x + (i - (len(present) - 1) / 2) * width, means, width * 0.92,
                   yerr=cis, capsize=2.4, label=name, color=color,
                   edgecolor="#222222", linewidth=0.5,
                   hatch="//" if "A*" in name else "", error_kw=dict(lw=0.7))
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in ops])
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.3, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_title("(a) Weighted Utility", fontsize=9)
    axes[1].set_title("(b) Mean uRLLC AoI", fontsize=9)
    axes[2].set_title("(c) Sum Spectral Efficiency", fontsize=9)
    axes[3].set_title("(d) Decision Latency", fontsize=9)
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", ncol=len(present), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save_figure(fig, fig_dir, "fig7_astar_comparison")


def generate_all_figures(cfg: dict, out_root: str = "results") -> list[str]:
    """Generate all six FedDRL-RSMA figures as PDF and 300-dpi PNG under ``out_root/figures``."""
    root = Path(out_root)
    summary = _load_summary(cfg or {}, root)
    if summary is None:
        print("[plotting] no summary available; skipping figure generation")
        return []
    if not (summary.get("groups") or {}):
        print("[plotting] summary contains no experiment groups; skipping figure generation")
        return []

    fig_dir = root / "figures"
    written: list[str] = []
    with plt.rc_context(ACADEMIC_RCPARAMS):
        plotters = [
            ("fig1_convergence", lambda: plot_fig1_convergence(summary, cfg, fig_dir)),
            ("fig2_main_bars", lambda: plot_fig2_main_bars(summary, cfg, fig_dir)),
            ("fig3_ablation_sensitivity", lambda: plot_fig3_ablation_sensitivity(summary, cfg, fig_dir)),
            ("fig4_robustness", lambda: plot_fig4_robustness(summary, cfg, fig_dir)),
            ("fig5_operating_points_radar", lambda: plot_fig5_operating_points_radar(summary, cfg, fig_dir)),
            ("fig6_policy_heatmaps", lambda: plot_fig6_policy_heatmaps(summary, cfg, fig_dir, root)),
            ("fig7_astar_comparison", lambda: plot_fig7_astar_comparison(summary, cfg, fig_dir)),
        ]
        for name, plotter in plotters:
            try:
                written.extend(plotter())
            except Exception as exc:
                print(f"[plotting] warning: {name} failed: {exc}")
    return written
