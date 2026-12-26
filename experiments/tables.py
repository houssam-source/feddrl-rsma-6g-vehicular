"""WSDM-style booktabs tables (Tables 1-5) in LaTeX, Markdown, and CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

PROPOSED_METHOD = "FedDRL-RSMA"
BEST_SUFFIX = "The best results are shown in bold; second-best are underlined."

OPERATING_POINTS: list[tuple[str, str]] = [
    ("throughput", "Throughput-oriented"),
    ("energy", "Energy-oriented"),
    ("freshness", "Freshness-oriented"),
]

ROBUSTNESS_SCENARIOS: list[tuple[str, str]] = [
    ("default", "Default (K=8, 120 km/h)"),
    ("K6_v120", "K6_v120 (K=6)"),
    ("K12_v120", "K12_v120 (K=12)"),
    ("K8_v140", "K8_v140 (K=8, 140 km/h)"),
    ("K12_v140", "K12_v140 (K=12, 140 km/h)"),
]

MAIN_METHODS: list[str] = [
    "Heuristic",
    "Centralized DRL",
    "FedDRL-NOMA",
    "FedDRL-RSMA (fixed tau=1)",
    "FedDRL-RSMA (fixed tau=4)",
    "FedDRL-RSMA (fixed tau=16)",
]

ROBUSTNESS_METHODS: list[str] = [
    "Heuristic",
    "Centralized DRL",
    "FedDRL-NOMA",
    "FedDRL-RSMA (fixed tau=4)",
]

ABLATION_VARIANTS: list[tuple[str, str]] = [
    ("w/o Meta-DQN (fixed tau=1)", "FedDRL-RSMA (fixed tau=1)"),
    ("w/o Meta-DQN (fixed tau=4)", "FedDRL-RSMA (fixed tau=4)"),
    ("w/o Meta-DQN (fixed tau=16)", "FedDRL-RSMA (fixed tau=16)"),
    ("w/o RSMA (NOMA)", "FedDRL-NOMA"),
    ("w/ Full-Model FL", "FedDRL-RSMA (full-model FL)"),
    ("w/ Centralized Agent", "Centralized DRL"),
    ("w/ Round-Robin Heuristic", "Heuristic"),
]

OVERHEAD_VARIANTS: list[tuple[str, str, str]] = [
    ("Meta-DQN (adaptive)", r"Meta-DQN (adaptive)", PROPOSED_METHOD),
    ("tau = 1", r"$\tau = 1$", "FedDRL-RSMA (fixed tau=1)"),
    ("tau = 2", r"$\tau = 2$", "FedDRL-RSMA (fixed tau=2)"),
    ("tau = 4", r"$\tau = 4$", "FedDRL-RSMA (fixed tau=4)"),
    ("tau = 8", r"$\tau = 8$", "FedDRL-RSMA (fixed tau=8)"),
    ("tau = 16", r"$\tau = 16$", "FedDRL-RSMA (fixed tau=16)"),
]

Stat = tuple[float, float | None]


@dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    decimals: int
    higher_better: bool
    scale: float = 1.0
    is_count: bool = False


UTILITY = MetricSpec("utility", "Utility", 3, True)
SE = MetricSpec("SE", "SE (bps/Hz)", 3, True)
EE = MetricSpec("EE", "EE (Mbit/J)", 2, True, scale=1e-6)
AOI = MetricSpec("mean_aoi", "AoI (slots)", 2, False)
QOS_VIOL = MetricSpec("qos_viol_rate", "QoS Viol. (%)", 1, False, scale=100.0)
N_AGGREGATIONS = MetricSpec("n_aggregations", "# Aggregations", 1, False, is_count=True)
UL_COMM = MetricSpec("total_ul_bytes", "UL Comm. (MB)", 1, False, scale=1e-6)
DL_COMM = MetricSpec("total_dl_bytes", "DL Comm. (MB)", 1, False, scale=1e-6)
TOTAL_COMM = MetricSpec("total_comm_bytes", "Total Comm. (MB)", 1, False, scale=1e-6)
TRAIN_TIME = MetricSpec("train_time_s", "Train Time (s)", 1, False)
C_SUM = MetricSpec("C_sum_mbps", "C_sum (Mbps)", 2, True)
P_TOT = MetricSpec("P_tot_w", "P_tot (W)", 2, False)
DELIVERY_RATE = MetricSpec("urllc_delivery_rate", "uRLLC Delivery (%)", 1, True, scale=100.0)

MAIN_METRICS = [UTILITY, SE, EE, AOI, QOS_VIOL]
COMPACT_METRICS = [UTILITY, SE, EE, AOI]


@dataclass
class ColumnGroup:
    title: str
    specs: list[MetricSpec]
    sublabels: list[str] | None = None

    def labels(self) -> list[str]:
        return self.sublabels if self.sublabels is not None else [s.label for s in self.specs]


@dataclass
class TableRow:
    stub: list[str]
    stats: list[Stat | None]
    separator: str | None = None
    rowspan: int = 0
    latex_stub: list[str] | None = None


@dataclass
class TableData:
    slug: str
    label: str
    caption: str
    stub_headers: list[str]
    groups: list[ColumnGroup]
    rows: list[TableRow]
    latex_stub_headers: list[str] | None = None
    metric_per_row: bool = False


_LATEX_ESCAPES = str.maketrans({
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
})


def escape_latex(text: str) -> str:
    return str(text).translate(_LATEX_ESCAPES)


def _is_finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _lookup_group(
    summary: dict,
    scenario: str,
    operating_point: str,
    fallback: str | None = None,
) -> dict | None:
    groups = summary.get("groups") or {}
    for op in (operating_point, fallback):
        if op is None:
            continue
        grp = groups.get(f"{scenario}__{op}")
        if isinstance(grp, dict):
            return grp
    accepted = {operating_point, fallback}
    for grp in groups.values():
        if isinstance(grp, dict) and grp.get("scenario") == scenario and grp.get("operating_point") in accepted:
            return grp
    return None


def _get_stat(group: dict | None, method: str, spec: MetricSpec) -> Stat | None:
    if not group:
        return None
    entry = ((group.get("methods") or {}).get(method) or {}).get("metrics", {}).get(spec.key)
    if not isinstance(entry, dict):
        return None
    mean = entry.get("mean")
    if not _is_finite(mean):
        return None
    ci = entry.get("ci95")
    return float(mean) * spec.scale, (float(ci) * spec.scale if _is_finite(ci) else None)


def rank_column(stats: list[Stat | None], higher_better: bool) -> list[str]:
    values = [s[0] for s in stats if s is not None]
    if not values:
        return [""] * len(stats)
    ordered = sorted(set(values), reverse=higher_better)
    best = ordered[0]
    second = ordered[1] if len(ordered) > 1 else None
    tags = []
    for s in stats:
        if s is None:
            tags.append("")
        elif s[0] == best:
            tags.append("best")
        elif second is not None and s[0] == second:
            tags.append("second")
        else:
            tags.append("")
    return tags


def _fmt_num(value: float, decimals: int) -> str:
    if abs(value) < 0.5 * 10 ** (-decimals):
        value = 0.0
    return f"{value:.{decimals}f}"


def format_cell(stat: Stat | None, spec: MetricSpec, style: str = "", fmt: str = "md") -> str:
    if stat is None:
        return "--"
    mean, ci = stat
    if spec.is_count:
        decimals = 0 if abs(mean - round(mean)) < 1e-9 else 1
        mean_str = str(int(round(mean))) if decimals == 0 else _fmt_num(mean, 1)
        if ci is None or (decimals == 0 and abs(ci) < 1e-9):
            body_md = mean_str
            body_tex = f"${mean_str}$"
        else:
            ci_str = _fmt_num(ci, 1)
            body_md = f"{mean_str} ± {ci_str}"
            body_tex = f"${mean_str}\\,\\pm\\,{ci_str}$"
    else:
        mean_str = _fmt_num(mean, spec.decimals)
        if ci is None:
            body_md = mean_str
            body_tex = f"${mean_str}$"
        else:
            ci_str = _fmt_num(ci, spec.decimals)
            body_md = f"{mean_str} ± {ci_str}"
            body_tex = f"${mean_str}\\,\\pm\\,{ci_str}$"

    if fmt == "latex":
        if style == "best":
            return f"\\textbf{{\\boldmath {body_tex}}}"
        if style == "second":
            return f"\\underline{{{body_tex}}}"
        return body_tex
    if fmt == "md":
        if style == "best":
            return f"**{body_md}**"
        if style == "second":
            return f"<u>{body_md}</u>"
    return body_md


def _cell_specs_and_tags(table: TableData) -> tuple[list[list[MetricSpec]], list[list[str]]]:
    n_rows = len(table.rows)
    if not table.metric_per_row:
        specs = [spec for grp in table.groups for spec in grp.specs]
        rankings = [
            rank_column([row.stats[c] for row in table.rows], spec.higher_better)
            for c, spec in enumerate(specs)
        ]
        return [specs] * n_rows, [[rankings[c][r] for c in range(len(specs))] for r in range(n_rows)]

    row_specs = table.groups[0].specs
    n_metrics = len(row_specs)
    n_groups = len(table.groups)
    cell_specs = [[row_specs[r % n_metrics]] * n_groups for r in range(n_rows)]
    tags = [[""] * n_groups for _ in range(n_rows)]
    for m, spec in enumerate(row_specs):
        block = list(range(m, n_rows, n_metrics))
        for c in range(n_groups):
            col_tags = rank_column([table.rows[r].stats[c] for r in block], spec.higher_better)
            for r, tag in zip(block, col_tags):
                tags[r][c] = tag
    return cell_specs, tags


def build_table6_astar_comparison(summary: dict, cfg: dict) -> TableData:
    """Paper vs. A* controllers across operating points (default scenario)."""
    LATENCY = MetricSpec("decision_ms_mean", "Decision (ms/slot)", 2, False)
    specs = [UTILITY, SE, EE, AOI, QOS_VIOL, LATENCY]
    groups = [ColumnGroup(title=label, specs=specs) for _, label in OPERATING_POINTS]
    variants = [
        ("FedDRL-RSMA (paper greedy)", "FedDRL-RSMA", None),
        ("FedDRL-RSMA + $A^*$", "FedDRL-RSMA (A*)", None),
        ("FedDRL-RSMA + $A^*$ ($\\gamma Q$)", "FedDRL-RSMA (A*+Q)", None),
        ("FedDRL-RSMA + $A^*$ (belief)", "FedDRL-RSMA (A*+belief)", None),
        ("FedDRL-RSMA + $A^*$ ($d=2$)", "FedDRL-RSMA (A*, d=2)", None),
        ("FedDRL-RSMA + dynamic manager", "FedDRL-RSMA (managed)", "midrule"),
    ]
    rows = []
    for label, method, sep in variants:
        stats: list[Stat | None] = []
        for op, _ in OPERATING_POINTS:
            grp = _lookup_group(summary, "default", op)
            stats.extend(_get_stat(grp, method, spec) for spec in specs)
        rows.append(TableRow(stub=[label], stats=stats, separator=sep))
    return TableData(
        slug="table6_astar_comparison",
        label="tab:astar_comparison",
        caption=(
            r"Paper result vs. A* controllers (5 seeds, mean $\pm$ 95% CI) in the default scenario. "
            r"$A^*$: best-first search over the Stage-1 scheduling tree with the learned DQN $Q$ as "
            r"heuristic and Eq. (44) terminal reward; belief: belief-expected AoI scoring; $d=2$: "
            f"2-slot delayed AoI feedback. {BEST_SUFFIX}"
        ),
        stub_headers=["Controller"],
        groups=groups,
        rows=rows,
    )


def build_table7_astar_robustness(summary: dict, cfg: dict) -> TableData:
    """A* controllers under the freshness operating point across deployment scenarios."""
    LATENCY = MetricSpec("decision_ms_mean", "Decision (ms)", 2, False)
    specs = [UTILITY, SE, EE, AOI, LATENCY]
    scenarios = [("default", "Default (K = 8)"), ("K12_v140", "K12_v140 (K = 12, 140 km/h)")]
    groups = [ColumnGroup(title=label, specs=specs) for _, label in scenarios]
    variants = [
        ("FedDRL-RSMA (paper greedy)", "FedDRL-RSMA", None),
        ("FedDRL-RSMA + $A^*$", "FedDRL-RSMA (A*)", None),
        ("FedDRL-RSMA + $A^*$ (belief)", "FedDRL-RSMA (A*+belief)", None),
        ("FedDRL-RSMA + $A^*$ ($d=2$)", "FedDRL-RSMA (A*, d=2)", None),
        ("FedDRL-RSMA + dynamic manager", "FedDRL-RSMA (managed)", "midrule"),
    ]
    rows = []
    for label, method, sep in variants:
        stats: list[Stat | None] = []
        for sc, _ in scenarios:
            grp = _lookup_group(summary, sc, "freshness")
            stats.extend(_get_stat(grp, method, spec) for spec in specs)
        rows.append(TableRow(stub=[label], stats=stats, separator=sep))
    return TableData(
        slug="table7_astar_robustness",
        label="tab:astar_robustness",
        caption=(
            r"Robustness of the A* controllers (freshness-oriented weights, 5 seeds, mean $\pm$ 95% CI). "
            f"{BEST_SUFFIX}"
        ),
        stub_headers=["Controller"],
        groups=groups,
        rows=rows,
    )

def build_table1_main_comparison(summary: dict, cfg: dict) -> TableData:
    groups = [ColumnGroup(title=label, specs=MAIN_METRICS) for _, label in OPERATING_POINTS]
    rows = []
    for method in MAIN_METHODS + [PROPOSED_METHOD]:
        stats: list[Stat | None] = []
        for op, _ in OPERATING_POINTS:
            grp = _lookup_group(summary, "default", op)
            stats.extend(_get_stat(grp, method, spec) for spec in MAIN_METRICS)
        rows.append(TableRow(
            stub=[method],
            stats=stats,
            separator="midrule" if method == PROPOSED_METHOD else None,
        ))
    return TableData(
        slug="table1_main_comparison",
        label="tab:main_comparison",
        caption=(
            "Main performance comparison across operating points in the default scenario "
            f"($K = 8$, up to $120$ km/h). {BEST_SUFFIX}"
        ),
        stub_headers=["Method"],
        groups=groups,
        rows=rows,
    )


def build_table5_robustness(summary: dict, cfg: dict) -> TableData:
    groups = [ColumnGroup(title=label, specs=COMPACT_METRICS) for _, label in ROBUSTNESS_SCENARIOS]
    scenario_groups = [
        _lookup_group(summary, sc, "freshness", fallback="throughput")
        for sc, _ in ROBUSTNESS_SCENARIOS
    ]
    rows = []
    methods = ROBUSTNESS_METHODS + [PROPOSED_METHOD]
    n_metrics = len(COMPACT_METRICS)
    for m_idx, method in enumerate(methods):
        for r_idx, spec in enumerate(COMPACT_METRICS):
            separator = None
            if r_idx == 0 and m_idx > 0:
                separator = "midrule" if method == PROPOSED_METHOD else "cmidrule"
            rows.append(TableRow(
                stub=[method, spec.label],
                stats=[_get_stat(grp, method, spec) for grp in scenario_groups],
                separator=separator,
                rowspan=n_metrics if r_idx == 0 else 0,
            ))
    return TableData(
        slug="table5_robustness",
        label="tab:robustness",
        caption=(
            "Robustness across vehicle densities ($K$) and mobility speeds under the freshness-oriented "
            f"operating point (throughput-oriented fallback). {BEST_SUFFIX}"
        ),
        stub_headers=["Method", "Metric"],
        groups=groups,
        rows=rows,
        metric_per_row=True,
    )


def build_table2_ablation(summary: dict, cfg: dict) -> TableData:
    groups = [ColumnGroup(title=label, specs=COMPACT_METRICS) for _, label in OPERATING_POINTS]
    rows = []
    entries = ABLATION_VARIANTS + [("Full FedDRL-RSMA", PROPOSED_METHOD)]
    for label, method in entries:
        stats: list[Stat | None] = []
        for op, _ in OPERATING_POINTS:
            grp = _lookup_group(summary, "default", op)
            stats.extend(_get_stat(grp, method, spec) for spec in COMPACT_METRICS)
        rows.append(TableRow(
            stub=[label],
            stats=stats,
            separator="midrule" if method == PROPOSED_METHOD else None,
        ))
    return TableData(
        slug="table2_ablation",
        label="tab:ablation",
        caption=f"Ablation study of FedDRL-RSMA components in the default scenario across operating points. {BEST_SUFFIX}",
        stub_headers=["Variant"],
        groups=groups,
        rows=rows,
    )


def build_table4_operating_points(summary: dict, cfg: dict) -> TableData:
    rsma_specs = [SE, EE, AOI, UTILITY]
    groups = [
        ColumnGroup(title=PROPOSED_METHOD, specs=rsma_specs),
        ColumnGroup(title="FedDRL-NOMA", specs=[UTILITY]),
        ColumnGroup(title="Heuristic", specs=[UTILITY]),
    ]
    cfg_weights = (cfg.get("objective") or {}).get("weights") or {}
    rows = []
    for op, label in OPERATING_POINTS:
        grp = _lookup_group(summary, "default", op)
        weights = (grp or {}).get("weights") or cfg_weights.get(op)
        if weights and len(weights) == 3 and all(_is_finite(w) for w in weights):
            w_str = ", ".join(f"{float(w):g}" for w in weights)
            stub_w, tex_w = f"({w_str})", f"$({w_str})$"
        else:
            stub_w = tex_w = "--"
        stats = [_get_stat(grp, PROPOSED_METHOD, spec) for spec in rsma_specs]
        stats.append(_get_stat(grp, "FedDRL-NOMA", UTILITY))
        stats.append(_get_stat(grp, "Heuristic", UTILITY))
        rows.append(TableRow(
            stub=[label, stub_w],
            latex_stub=[escape_latex(label), tex_w],
            stats=stats,
        ))
    return TableData(
        slug="table4_operating_points",
        label="tab:operating_points",
        caption=(
            r"Operating-point weight sweep $(w_{\mathrm{SE}}, w_{\mathrm{EE}}, w_{\mathrm{AoI}})$ "
            f"in the default scenario. {BEST_SUFFIX}"
        ),
        stub_headers=["Operating Point", "Weights (w_{SE}, w_{EE}, w_{AoI})"],
        latex_stub_headers=[
            "Operating Point",
            r"Weights $(w_{\mathrm{SE}}, w_{\mathrm{EE}}, w_{\mathrm{AoI}})$",
        ],
        groups=groups,
        rows=rows,
    )


def build_table3_overhead(summary: dict, cfg: dict) -> TableData:
    specs = [N_AGGREGATIONS, UL_COMM, DL_COMM, TOTAL_COMM, TRAIN_TIME, UTILITY]
    grp = _lookup_group(summary, "default", "throughput")
    rows = []
    for idx, (label, tex_label, method) in enumerate(OVERHEAD_VARIANTS):
        rows.append(TableRow(
            stub=[label],
            latex_stub=[tex_label],
            stats=[_get_stat(grp, method, spec) for spec in specs],
            separator="midrule" if idx == 1 else None,
        ))
    return TableData(
        slug="table3_overhead",
        label="tab:overhead",
        caption=(
            r"Communication and training-overhead sensitivity to the aggregation interval $\tau$ "
            f"in the default throughput-oriented setting. {BEST_SUFFIX}"
        ),
        stub_headers=["Configuration"],
        groups=[ColumnGroup(title="", specs=specs)],
        rows=rows,
    )


def _column_spans(table: TableData) -> list[tuple[int, int]]:
    spans = []
    col = len(table.stub_headers) + 1
    for grp in table.groups:
        spans.append((col, col + len(grp.specs) - 1))
        col += len(grp.specs)
    return spans


def render_latex(table: TableData) -> str:
    n_stub = len(table.stub_headers)
    n_data = sum(len(g.specs) for g in table.groups)
    spans = _column_spans(table)
    stub_headers = table.latex_stub_headers or [escape_latex(h) for h in table.stub_headers]
    two_row_header = len(table.groups) > 1 or bool(table.groups[0].title)
    cell_specs, cell_tags = _cell_specs_and_tags(table)

    lines = [
        r"\begin{table*}[t]",
        f"\\caption{{{table.caption}}}\\label{{{table.label}}}",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{'l' * n_stub + 'c' * n_data}}}",
        r"\toprule",
    ]

    if two_row_header:
        top_cells = [f"\\multirow{{2}}{{*}}{{{h}}}" for h in stub_headers]
        for grp, (s, e) in zip(table.groups, spans):
            top_cells.append(f"\\multicolumn{{{e - s + 1}}}{{c}}{{{escape_latex(grp.title)}}}")
        lines.append(" & ".join(top_cells) + r" \\")
        cmidrules = [
            f"\\cmidrule(l){{{s}-{e}}}" if e > s else f"\\cmidrule(lr){{{s}-{e}}}"
            for s, e in spans
        ]
        lines.append(" ".join(cmidrules))
        sub_cells = [""] * n_stub
        for grp in table.groups:
            sub_cells.extend(escape_latex(lbl) for lbl in grp.labels())
        lines.append(" & ".join(sub_cells) + r" \\")
    else:
        header = list(stub_headers)
        for grp in table.groups:
            header.extend(escape_latex(lbl) for lbl in grp.labels())
        lines.append(" & ".join(header) + r" \\")
    lines.append(r"\midrule")

    block_cmidrule = " ".join(
        f"\\cmidrule(l){{{s}-{e}}}" for s, e in [(1, n_stub)] + spans
    )
    multirow_remaining = 0
    for r_idx, row in enumerate(table.rows):
        if row.separator == "midrule":
            lines.append(r"\midrule")
        elif row.separator == "cmidrule":
            lines.append(block_cmidrule)
        stub_vals = list(row.latex_stub or [escape_latex(v) for v in row.stub])
        if row.rowspan > 0 and stub_vals:
            stub_vals[0] = f"\\multirow{{{row.rowspan}}}{{*}}{{{stub_vals[0]}}}"
            multirow_remaining = row.rowspan - 1
        elif multirow_remaining > 0 and stub_vals:
            stub_vals[0] = ""
            multirow_remaining -= 1
        cells = stub_vals + [
            format_cell(stat, spec, style=tag, fmt="latex")
            for stat, spec, tag in zip(row.stats, cell_specs[r_idx], cell_tags[r_idx])
        ]
        lines.append(" & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
    ])
    return "\n".join(lines)


def _md_escape(text: str) -> str:
    return str(text).replace("|", r"\|")


def _flat_headers(table: TableData) -> list[str]:
    headers = list(table.stub_headers)
    grouped = len(table.groups) > 1 or bool(table.groups[0].title)
    for grp in table.groups:
        for label in grp.labels():
            headers.append(f"{grp.title} {label}" if grouped and grp.title else label)
    return headers


def render_markdown(table: TableData) -> str:
    headers = [_md_escape(h) for h in _flat_headers(table)]
    cell_specs, cell_tags = _cell_specs_and_tags(table)
    lines = [
        f"**{table.caption}**",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r_idx, row in enumerate(table.rows):
        cells = [_md_escape(v) for v in row.stub]
        cells.extend(
            format_cell(stat, spec, style=tag, fmt="md")
            for stat, spec, tag in zip(row.stats, cell_specs[r_idx], cell_tags[r_idx])
        )
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def write_csv(table: TableData, path: Path) -> None:
    cell_specs, _ = _cell_specs_and_tags(table)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(_flat_headers(table))
        for r_idx, row in enumerate(table.rows):
            cells = list(row.stub) + [
                format_cell(stat, spec, fmt="csv")
                for stat, spec in zip(row.stats, cell_specs[r_idx])
            ]
            writer.writerow(cells)


def build_table8_edge_cases(summary: dict, cfg: dict) -> TableData:
    """Edge-case benchmark: extreme/operational corner scenarios, 3 controllers."""
    LATENCY = MetricSpec("decision_ms_mean", "Decision (ms)", 1, False)
    specs = [UTILITY, AOI, LATENCY]
    edge_names = [sc["name"] for sc in cfg["experiments"].get("edge_scenarios", [])]
    labels = {
        "K16_v120": "K = 16 (overload)",
        "K8_v180": "180 km/h (extreme Doppler)",
        "K8_v10": "5-15 km/h (near-static)",
        "K6U2E_v120": "uRLLC-heavy (6+2)",
        "K2U6E_v120": "eMBB-heavy (2+6)",
        "K8_shadow8": "8 dB shadowing (deep fade)",
        "K8_pmax20": "20 dBm P_max (power-starved)",
        "K8_rmin2": "2 Mbps uRLLC QoS (strict)",
    }
    groups = []
    for name in edge_names:
        grp = _lookup_group(summary, name, "freshness", fallback="throughput")
        if grp is not None:
            groups.append(ColumnGroup(title=labels.get(name, name), specs=specs))
    variants = [
        ("FedDRL-RSMA (paper)", "FedDRL-RSMA", None),
        ("FedDRL-RSMA + $A^*$", "FedDRL-RSMA (A*)", None),
        ("FedDRL-RSMA + dyn. manager", "FedDRL-RSMA (managed)", "midrule"),
    ]
    rows = []
    for label, method, sep in variants:
        stats = []
        for name in edge_names:
            grp = _lookup_group(summary, name, "freshness", fallback="throughput")
            stats.extend(_get_stat(grp, method, spec) for spec in specs)
        rows.append(TableRow(stub=[label], stats=stats, separator=sep))
    return TableData(
        slug="table8_edge_cases",
        label="tab:edge_cases",
        caption=(
            r"Edge-case benchmark (5 seeds, mean $\pm$ 95% CI; freshness-oriented weights with "
            r"throughput-oriented fallback): overload, extreme/low mobility, traffic-mix stress, deep fade, "
            r"power starvation, and strict uRLLC QoS. " + BEST_SUFFIX
        ),
        stub_headers=["Controller"],
        groups=groups,
        rows=rows,
    )


TABLE_BUILDERS: list[Callable[[dict, dict], TableData]] = [
    build_table1_main_comparison,
    build_table2_ablation,
    build_table3_overhead,
    build_table4_operating_points,
    build_table5_robustness,
    build_table6_astar_comparison,
    build_table7_astar_robustness,
    build_table8_edge_cases,
]

# Backward-compatible aliases (builder names now match PDF/LaTeX table numbering)
build_table2_robustness = build_table5_robustness
build_table3_ablation = build_table2_ablation
build_table5_overhead = build_table3_overhead


def _load_summary(cfg: dict, out_root: str) -> dict:
    summary_path = Path(out_root) / "summary" / "summary.json"
    if summary_path.is_file():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    from experiments.evaluate import build_summary
    return build_summary(cfg, out_root=out_root)


def generate_tables(cfg: dict, out_root: str = "results") -> list[str]:
    summary = _load_summary(cfg, out_root)
    tables_dir = Path(out_root) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    latex_parts = [
        "% Combined LaTeX tables generated by experiments/tables.py",
        r"% Required packages: \usepackage{booktabs}, \usepackage{multirow}, \usepackage{graphicx}",
        "",
    ]
    for builder in TABLE_BUILDERS:
        table = builder(summary, cfg)
        tex = render_latex(table)
        tex_path = tables_dir / f"{table.slug}.tex"
        md_path = tables_dir / f"{table.slug}.md"
        csv_path = tables_dir / f"{table.slug}.csv"
        tex_path.write_text(tex, encoding="utf-8")
        md_path.write_text(render_markdown(table), encoding="utf-8")
        write_csv(table, csv_path)
        written.extend([str(tex_path), str(md_path), str(csv_path)])
        latex_parts.append(tex)

    combined_path = tables_dir / "all_tables.tex"
    combined_path.write_text("\n".join(latex_parts), encoding="utf-8")
    written.append(str(combined_path))
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate WSDM-style Tables 1-5 (.tex/.md/.csv)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    import yaml
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = generate_tables(cfg, args.out)
    print(f"[tables] wrote {len(paths)} files to {Path(args.out) / 'tables'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
