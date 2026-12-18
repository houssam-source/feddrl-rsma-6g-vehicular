"""Auto-generate results/REPORT.md from summary.json.

Mirrors the four empty Section VI subsections of the source draft
(VI-A Simulation Setup, VI-B Federation Strategy and Communication Cost,
VI-C Ablation Study, VI-D Discussion and Limitations) and fills them with
WSDM-style mean +/- 95% CI tables and quantitative observations.
"""

import json
from pathlib import Path


def _fmt(st: dict, scale: float = 1.0, digits: int = 3, suffix: str = "") -> str:
    if not st or st.get("n", 0) == 0:
        return "`--`"
    m = st["mean"] * scale
    c = st["ci95"] * scale
    if digits == 0:
        return f"`{m:.0f} ± {c:.0f}{suffix}`"
    return f"`{m:.{digits}f} ± {c:.{digits}f}{suffix}`"


def _mean(g: dict | None, method: str, metric: str) -> float | None:
    if not g or method not in g["methods"]:
        return None
    st = g["methods"][method]["metrics"].get(metric, {})
    if st.get("n", 0) == 0:
        return None
    return st["mean"]


def _best_method(g: dict, metric: str, higher_better: bool = True):
    cands = [
        (m["metrics"][metric]["mean"], name)
        for name, m in g["methods"].items()
        if m["metrics"].get(metric, {}).get("n", 0) > 0
    ]
    if not cands:
        return None, None
    return (max if higher_better else min)(cands, key=lambda x: x[0])


def write_results_report(cfg: dict, out_root: str = "results") -> Path:
    out = Path(out_root)
    summary = json.loads((out / "summary" / "summary.json").read_text(encoding="utf-8"))
    groups = summary["groups"]
    seeds = summary["seed_list"]
    lines = []
    add = lines.append

    add("# VI. Simulation Results and Discussion")
    add("")
    add(f"> Auto-generated from `results/summary/summary.json` over **{summary['n_runs']} runs** ({len(seeds)} seeds: `{seeds}`). ")
    add("> All entries are **mean ± 95% CI** (two-sided Student-t). Normalization anchors and the 16-dim PCA basis are fitted **exclusively on the training calibration split** and frozen for validation/test. ")
    add("> Presentation follows the WSDM experiment format (grouped tables, bold best / underlined second-best, 95% CI plots, overhead sensitivity).")
    add("")

    # ------------------------------------------------------------------
    # VI-A. Simulation Setup
    # ------------------------------------------------------------------
    add("## VI-A. Simulation Setup")
    add("")
    add("| Component | Configuration |")
    add("|---|---|")
    add(f"| Antennas / RF chains | N = {cfg['system']['N_antennas']} ULA, N_RF = {cfg['system']['N_RF']} (fully-connected hybrid) **[ASSUMPTION: N_RF]** |")
    add(f"| Carrier / bandwidth | f_c = {cfg['system']['carrier_freq_hz']/1e9:.0f} GHz, BW = {cfg['system']['total_bandwidth_hz']/1e6:.0f} MHz, {cfg['system']['n_rb_total']} RBs ({cfg['system']['n_rb_total']-cfg['system']['n_rb_reserved']} data + {cfg['system']['n_rb_reserved']} reserved) |")
    add(f"| Frame / decision | {cfg['system']['frame_duration_s']*1e3:.0f} ms frame = {cfg['system']['mini_slots_per_frame']} mini-slots of {cfg['system']['mini_slot_duration_s']*1e3:.3f} ms |")
    add(f"| Default traffic | K_U = {cfg['system']['n_urllc']} uRLLC + K_E = {cfg['system']['n_embb']} eMBB, v ∈ [{cfg['channel']['speed_min_kmh']:.0f}, {cfg['channel']['speed_max_kmh']:.0f}] km/h **[ASSUMPTION]** |")
    add(f"| Channel | Saleh–Valenzuela L = {cfg['channel']['L_paths']}, α_PL = {cfg['channel']['path_loss_exponent']} **[ASSUMPTION]**, shadowing σ = {cfg['channel']['shadowing_std_db']} dB **[ASSUMPTION]**, Gauss–Markov ρ_k = J_0(2π f_D T_m) |")
    add(f"| FBL / QoS | Polyanskiy normal approx., ε_U = {cfg['fbl']['epsilon_urllc']:.0e} **[ASSUMPTION]**, R_min = {cfg['constraints']['r_min_embb_mbps']} Mbps (eMBB) / {cfg['constraints']['r_min_urllc_mbps']} Mbps (uRLLC) **[ASSUMPTION]** |")
    add(f"| Power | P_max = {cfg['phy']['p_max_dbm']:.0f} dBm **[ASSUMPTION]**, η_PA = {cfg['power']['eta_pa']} **[ASSUMPTION]**, P_RF = {cfg['power']['p_rf_w']*1e3:.0f} mW, P_PS = {cfg['power']['p_ps_w']*1e3:.0f} mW, P_BB = {cfg['power']['p_bb_w']} W **[ASSUMPTION]** |")
    add(f"| Training budget | R = {cfg['training']['rounds']} rounds, E = {cfg['federated']['local_updates_E']} local updates, V_r = all K clients, sketches d_sk = {cfg['federated']['sketch_dim']} × {cfg['federated']['sketch_bits_per_scalar']} bits **[ASSUMPTION]** |")
    add("")

    order = [
        "Heuristic", "Centralized DRL", "FedDRL-NOMA",
        "FedDRL-RSMA (fixed tau=1)", "FedDRL-RSMA (fixed tau=4)", "FedDRL-RSMA (fixed tau=16)",
        "FedDRL-RSMA",
    ]

    def comparison_table(g: dict):
        add("| Method | Utility ↑ | SE (bps/Hz) ↑ | EE (Mbit/J) ↑ | uRLLC AoI (slots) ↓ | QoS Viol. (%) ↓ | Comm. (MB) ↓ | Aggregations ↓ |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m in order:
            if m not in g["methods"]:
                continue
            mm = g["methods"][m]["metrics"]
            label = f"**{m}**" if m == "FedDRL-RSMA" else m
            add(
                f"| {label} | {_fmt(mm['utility'])} | {_fmt(mm['SE'])} | {_fmt(mm['EE'], 1e-6, 2)} | "
                f"{_fmt(mm['mean_aoi'], 1, 2)} | {_fmt(mm['qos_viol_rate'], 100, 1)} | "
                f"{_fmt(mm['total_comm_bytes'], 1e-6, 1)} | {_fmt(mm['n_aggregations'], 1, 0)} |"
            )

    # ------------------------------------------------------------------
    # VI-B. Federation Strategy and Communication Cost
    # ------------------------------------------------------------------
    add("## VI-B. Federation Strategy and Communication Cost")
    add("")
    add("### Main comparison across operating points (Default scenario, K = 8)")
    add("")
    for op in ["throughput", "energy", "freshness"]:
        g = groups.get(f"default__{op}")
        if not g:
            continue
        add(f"#### {op.capitalize()}-oriented — (w_SE, w_EE, w_AoI) = {tuple(g['weights'])}")
        add("")
        comparison_table(g)
        add("")

    g_tp = groups.get("default__throughput", {"methods": {}})
    add("### Adaptive Meta-DQN τ vs. fixed aggregation intervals")
    add("")
    add("| Aggregation policy | Utility ↑ | Total Comm. (MB) ↓ | UL Comm. (MB) ↓ | DL Comm. (MB) ↓ | Aggregations ↓ | Train Time (s) ↓ |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for label, key in [
        ("Meta-DQN adaptive (proposed)", "FedDRL-RSMA"),
        ("Fixed τ = 1", "FedDRL-RSMA (fixed tau=1)"),
        ("Fixed τ = 2", "FedDRL-RSMA (fixed tau=2)"),
        ("Fixed τ = 4", "FedDRL-RSMA (fixed tau=4)"),
        ("Fixed τ = 8", "FedDRL-RSMA (fixed tau=8)"),
        ("Fixed τ = 16", "FedDRL-RSMA (fixed tau=16)"),
        ("Centralized DRL (full trajectories)", "Centralized DRL"),
        ("Round-robin Heuristic (no FL)", "Heuristic"),
    ]:
        if key in g_tp["methods"]:
            mm = g_tp["methods"][key]["metrics"]
            add(
                f"| {label} | {_fmt(mm['utility'])} | {_fmt(mm['total_comm_bytes'], 1e-6, 1)} | "
                f"{_fmt(mm['total_ul_bytes'], 1e-6, 1)} | {_fmt(mm['total_dl_bytes'], 1e-6, 1)} | "
                f"{_fmt(mm['n_aggregations'], 1, 0)} | {_fmt(mm['train_time_s'], 1, 1)} |"
            )
    add("")

    # ------------------------------------------------------------------
    # VI-C. Ablation Study
    # ------------------------------------------------------------------
    add("## VI-C. Ablation Study")
    add("")
    add("### (a) Actor-only federation vs. full-model federation")
    add("")
    add("| Variant | Utility ↑ | SE ↑ | EE (Mbit/J) ↑ | AoI ↓ | Comm. (MB) ↓ |")
    add("|---|---:|---:|---:|---:|---:|")
    for label, key in [("Actor-only FL (proposed)", "FedDRL-RSMA"), ("Full-model FL (DQN + actor + critic)", "FedDRL-RSMA (full-model FL)")]:
        if key in g_tp["methods"]:
            mm = g_tp["methods"][key]["metrics"]
            add(f"| {label} | {_fmt(mm['utility'])} | {_fmt(mm['SE'])} | {_fmt(mm['EE'], 1e-6, 2)} | {_fmt(mm['mean_aoi'], 1, 2)} | {_fmt(mm['total_comm_bytes'], 1e-6, 1)} |")
    add("")
    add("### (b) Robustness and scalability (K ∈ {6, 8, 12}, speeds up to 140 km/h; freshness-oriented)")
    add("")
    add("| Scenario | Method | Utility ↑ | SE ↑ | EE (Mbit/J) ↑ | AoI ↓ | QoS Viol. (%) ↓ |")
    add("|---|---|---:|---:|---:|---:|---:|")
    for sc in ["default", "K6_v120", "K12_v120", "K8_v140", "K12_v140"]:
        g = groups.get(f"{sc}__freshness") or groups.get(f"{sc}__throughput")
        if not g:
            continue
        for m in ["FedDRL-RSMA", "FedDRL-NOMA", "FedDRL-RSMA (fixed tau=4)", "Centralized DRL", "Heuristic"]:
            if m not in g["methods"]:
                continue
            mm = g["methods"][m]["metrics"]
            add(
                f"| {sc} | {m} | {_fmt(mm['utility'])} | {_fmt(mm['SE'])} | {_fmt(mm['EE'], 1e-6, 2)} | "
                f"{_fmt(mm['mean_aoi'], 1, 2)} | {_fmt(mm['qos_viol_rate'], 100, 1)} |"
            )
    add("")

    # ------------------------------------------------------------------
    # VI-D. Discussion and Limitations
    # ------------------------------------------------------------------
    add("## VI-D. Discussion and Limitations")
    add("")
    # Quantitative observations computed directly from results
    obs = []
    u_prop = _mean(g_tp, "FedDRL-RSMA", "utility")
    c_prop = _mean(g_tp, "FedDRL-RSMA", "total_comm_bytes")
    c_tau1 = _mean(g_tp, "FedDRL-RSMA (fixed tau=1)", "total_comm_bytes")
    c_cent = _mean(g_tp, "Centralized DRL", "total_comm_bytes")
    fixed_utils = [
        _mean(g_tp, f"FedDRL-RSMA (fixed tau={t})", "utility")
        for t in [1, 2, 4, 8, 16]
    ]
    fixed_utils = [v for v in fixed_utils if v is not None]
    if u_prop is not None and fixed_utils:
        best_f = max(fixed_utils)
        delta_pct = (u_prop - best_f) / max(abs(best_f), 1e-9) * 100.0
        obs.append(
            f"- **Adaptive aggregation:** Meta-DQN achieves utility `{u_prop:.4f}` vs. best fixed-τ utility `{best_f:.4f}` "
            f"({delta_pct:+.2f}%)."
        )
    if c_prop and c_tau1:
        obs.append(
            f"- **Communication savings:** Adaptive τ uses `{c_prop/1e6:.1f} MB` vs. `{c_tau1/1e6:.1f} MB` for τ = 1 "
            f"({(1 - c_prop/c_tau1)*100:.1f}% reduction)"
            + (f" and vs. `{c_cent/1e6:.1f} MB` for Centralized DRL ({(1 - c_prop/c_cent)*100:.1f}% reduction)." if c_cent else ".")
        )
    for op in ["throughput", "energy", "freshness"]:
        g = groups.get(f"default__{op}")
        u_r = _mean(g, "FedDRL-RSMA", "utility")
        u_n = _mean(g, "FedDRL-NOMA", "utility")
        a_r = _mean(g, "FedDRL-RSMA", "mean_aoi")
        a_n = _mean(g, "FedDRL-NOMA", "mean_aoi")
        if u_r is not None and u_n is not None:
            obs.append(
                f"- **RSMA vs. NOMA ({op}):** FedDRL-RSMA utility `{u_r:.4f}` vs. NOMA `{u_n:.4f}` "
                f"({(u_r - u_n)/max(abs(u_n),1e-9)*100:+.2f}%); mean uRLLC AoI `{a_r:.2f}` vs. `{a_n:.2f}` mini-slots."
            )
    u6 = _mean(groups.get("K6_v120__freshness"), "FedDRL-RSMA", "utility")
    u12 = _mean(groups.get("K12_v120__freshness"), "FedDRL-RSMA", "utility")
    u12_140 = _mean(groups.get("K12_v140__freshness"), "FedDRL-RSMA", "utility")
    if u6 is not None and u12 is not None:
        obs.append(
            f"- **Scalability:** Freshness-oriented utility moves from `{u6:.4f}` (K=6) to `{u12:.4f}` (K=12)"
            + (f" and `{u12_140:.4f}` at K=12, 140 km/h." if u12_140 is not None else ".")
        )
    if obs:
        add("\n".join(obs))
        add("")
    add("**Limitations.** Section VI of the source draft was empty; all simulation parameters not fixed in Sections III–V "
        "(RF chains, path-loss/shadowing, `β_0` reference, NR FBL blocklength mapping, circuit power constants, QoS thresholds, "
        "DRL hyperparameters, sketch normalization budgets, and round/episode counts) are explicit **[ASSUMPTION]** choices in "
        "`config.yaml` (see root `REPORT.md`). Calibration anchors are min/max-normalized per scenario from training-only "
        "calibration rollouts, so weighted utilities are comparable across methods within a scenario but should not be "
        "interpreted as absolute physical units across different vehicle counts/speed ranges. Centralized DRL is included "
        "as a full-trajectory-sharing reference rather than a strict mathematical upper bound.")
    add("")
    add("## Generated Artifacts")
    add("")
    add("- WSDM booktabs tables (best bold / second-best underlined): `results/tables/table{1..5}_*.{tex,md,csv}` and `all_tables.tex`")
    add("- Multi-panel figures with 95% CI: `results/figures/fig{1..6}_*.{pdf,png}`")
    add("- Compiled 8-page WSDM-style PDF (two-column, all tables & figures): `results/FedDRL_RSMA_Results.pdf` (rebuild: `python -m experiments.build_pdf`)")
    add("- Editable LaTeX source: `results/paper/FedDRL_RSMA_Experiments.tex`")
    add("- Flat summary CSV: `results/summary/summary.csv`")
    add("- Raw per-seed runs & frozen calibrations: `results/raw/`, `results/calibration/`")
    add("")

    path = out / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
