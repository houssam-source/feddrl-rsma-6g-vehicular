# Figures

All figures from the two report PDFs ([main results](../FedDRL_RSMA_Results.pdf) and
[A* comparison](../FedDRL_RSMA_AStar_Report.pdf)), plus the architecture diagram.
Vector (PDF) versions live in [`results/figures/`](../results/figures/); PNGs here are 300 dpi.

| File | Content | Appears in |
|---|---|---|
| `fig0_architecture.png` | System architecture: 3-stage FedDRL + A* wrapper + shared belief | README §1 |
| `fig1_convergence.png` | Validation convergence (utility, SE, EE, AoI) with 95% CI bands | Main report, Fig. 1 |
| `fig2_main_bars.png` | Paper baselines across operating points (mean ± 95% CI) | Main report, Fig. 2 |
| `fig3_ablation_sensitivity.png` | Ablations + fixed-τ vs. Meta-DQN sensitivity | Main report, Fig. 4 |
| `fig4_robustness.png` | K ∈ {6, 8, 12} and speeds up to 140 km/h | Main report, Fig. 5 |
| `fig5_operating_points_radar.png` | Multi-metric radar + operating-point sweep | Main report, Fig. 3 |
| `fig6_policy_heatmaps.png` | RB schedule / power heatmaps, AoI trace, Meta-DQN τ + drift | Main report, Fig. 6 |
| `fig7_astar_comparison.png` | **Paper vs. A\* controllers**: utility, AoI, SE, decision latency | Comparison report, Fig. 1 |

Regenerate with `python main.py --plots-only` (data: `results/summary/summary.json`).
