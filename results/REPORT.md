# VI. Simulation Results and Discussion

> Auto-generated from `results/summary/summary.json` over **1235 runs** (5 seeds: `[42, 43, 44, 45, 46]`). 
> All entries are **mean ± 95% CI** (two-sided Student-t). Normalization anchors and the 16-dim PCA basis are fitted **exclusively on the training calibration split** and frozen for validation/test. 
> Presentation follows the WSDM experiment format (grouped tables, bold best / underlined second-best, 95% CI plots, overhead sensitivity).

## VI-A. Simulation Setup

| Component | Configuration |
|---|---|
| Antennas / RF chains | N = 32 ULA, N_RF = 4 (fully-connected hybrid) **[ASSUMPTION: N_RF]** |
| Carrier / bandwidth | f_c = 28 GHz, BW = 100 MHz, 9 RBs (6 data + 3 reserved) |
| Frame / decision | 1 ms frame = 8 mini-slots of 0.125 ms |
| Default traffic | K_U = 4 uRLLC + K_E = 4 eMBB, v ∈ [30, 120] km/h **[ASSUMPTION]** |
| Channel | Saleh–Valenzuela L = 3, α_PL = 2.5 **[ASSUMPTION]**, shadowing σ = 4.0 dB **[ASSUMPTION]**, Gauss–Markov ρ_k = J_0(2π f_D T_m) |
| FBL / QoS | Polyanskiy normal approx., ε_U = 1e-05 **[ASSUMPTION]**, R_min = 5.0 Mbps (eMBB) / 0.5 Mbps (uRLLC) **[ASSUMPTION]** |
| Power | P_max = 30 dBm **[ASSUMPTION]**, η_PA = 0.4 **[ASSUMPTION]**, P_RF = 300 mW, P_PS = 40 mW, P_BB = 1.0 W **[ASSUMPTION]** |
| Training budget | R = 100 rounds, E = 5 local updates, V_r = all K clients, sketches d_sk = 64 × 32 bits **[ASSUMPTION]** |

## VI-B. Federation Strategy and Communication Cost

### Main comparison across operating points (Default scenario, K = 8)

#### Throughput-oriented — (w_SE, w_EE, w_AoI) = (0.5, 0.2, 0.3)

| Method | Utility ↑ | SE (bps/Hz) ↑ | EE (Mbit/J) ↑ | uRLLC AoI (slots) ↓ | QoS Viol. (%) ↓ | Comm. (MB) ↓ | Aggregations ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heuristic | `0.108 ± 0.017` | `1.465 ± 0.012` | `14.98 ± 0.12` | `2.25 ± 0.00` | `0.3 ± 0.1` | `0.0 ± 0.0` | `0 ± 0` |
| Centralized DRL | `0.240 ± 0.050` | `2.651 ± 0.125` | `33.17 ± 1.56` | `4.07 ± 0.86` | `5.8 ± 1.5` | `402.4 ± 0.0` | `100 ± 0` |
| FedDRL-NOMA | `0.400 ± 0.029` | `3.608 ± 0.122` | `41.73 ± 0.78` | `3.22 ± 1.01` | `9.0 ± 1.6` | `129.9 ± 25.4` | `17 ± 3` |
| FedDRL-RSMA (fixed tau=1) | `0.261 ± 0.018` | `2.781 ± 0.253` | `34.79 ± 3.16` | `4.01 ± 1.27` | `6.4 ± 1.3` | `772.1 ± 0.0` | `100 ± 0` |
| FedDRL-RSMA (fixed tau=4) | `0.344 ± 0.051` | `2.952 ± 0.321` | `34.52 ± 2.49` | `2.24 ± 0.33` | `5.9 ± 0.7` | `193.2 ± 0.0` | `25 ± 0` |
| FedDRL-RSMA (fixed tau=16) | `0.345 ± 0.055` | `2.953 ± 0.214` | `33.84 ± 1.40` | `2.21 ± 0.18` | `8.3 ± 1.9` | `46.5 ± 0.0` | `6 ± 0` |
| **FedDRL-RSMA** | `0.296 ± 0.039` | `2.737 ± 0.185` | `33.01 ± 1.82` | `2.71 ± 0.63` | `5.9 ± 2.2` | `127.8 ± 28.8` | `17 ± 4` |

#### Energy-oriented — (w_SE, w_EE, w_AoI) = (0.2, 0.6, 0.2)

| Method | Utility ↑ | SE (bps/Hz) ↑ | EE (Mbit/J) ↑ | uRLLC AoI (slots) ↓ | QoS Viol. (%) ↓ | Comm. (MB) ↓ | Aggregations ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heuristic | `0.137 ± 0.017` | `1.465 ± 0.012` | `14.98 ± 0.12` | `2.25 ± 0.00` | `0.3 ± 0.1` | `0.0 ± 0.0` | `0 ± 0` |
| Centralized DRL | `0.367 ± 0.059` | `2.813 ± 0.255` | `33.25 ± 2.49` | `3.62 ± 0.55` | `7.7 ± 3.1` | `402.4 ± 0.0` | `100 ± 0` |
| FedDRL-NOMA | `0.480 ± 0.046` | `3.392 ± 0.109` | `38.72 ± 0.52` | `2.58 ± 0.40` | `7.1 ± 1.7` | `171.6 ± 58.8` | `22 ± 8` |
| FedDRL-RSMA (fixed tau=1) | `0.395 ± 0.038` | `3.318 ± 0.130` | `36.27 ± 1.42` | `4.68 ± 0.96` | `5.5 ± 1.5` | `772.1 ± 0.0` | `100 ± 0` |
| FedDRL-RSMA (fixed tau=4) | `0.305 ± 0.054` | `2.537 ± 0.239` | `29.83 ± 1.83` | `4.16 ± 0.78` | `5.5 ± 2.3` | `193.2 ± 0.0` | `25 ± 0` |
| FedDRL-RSMA (fixed tau=16) | `0.434 ± 0.042` | `3.137 ± 0.140` | `36.19 ± 1.89` | `2.80 ± 0.27` | `9.7 ± 3.2` | `46.5 ± 0.0` | `6 ± 0` |
| **FedDRL-RSMA** | `0.382 ± 0.046` | `3.014 ± 0.191` | `35.45 ± 1.52` | `4.28 ± 1.03` | `5.0 ± 1.3` | `127.8 ± 28.8` | `17 ± 4` |

#### Freshness-oriented — (w_SE, w_EE, w_AoI) = (0.2, 0.2, 0.6)

| Method | Utility ↑ | SE (bps/Hz) ↑ | EE (Mbit/J) ↑ | uRLLC AoI (slots) ↓ | QoS Viol. (%) ↓ | Comm. (MB) ↓ | Aggregations ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heuristic | `-0.027 ± 0.016` | `1.465 ± 0.012` | `14.98 ± 0.12` | `2.25 ± 0.00` | `0.3 ± 0.1` | `0.0 ± 0.0` | `0 ± 0` |
| Centralized DRL | `0.080 ± 0.057` | `3.086 ± 0.164` | `35.50 ± 1.06` | `2.80 ± 0.64` | `6.3 ± 1.8` | `402.4 ± 0.0` | `100 ± 0` |
| FedDRL-NOMA | `0.129 ± 0.027` | `3.193 ± 0.150` | `38.54 ± 0.87` | `2.34 ± 0.12` | `9.3 ± 2.9` | `187.0 ± 53.9` | `24 ± 7` |
| FedDRL-RSMA (fixed tau=1) | `0.126 ± 0.066` | `2.799 ± 0.312` | `33.72 ± 2.74` | `1.97 ± 0.47` | `7.2 ± 3.7` | `772.1 ± 0.0` | `100 ± 0` |
| FedDRL-RSMA (fixed tau=4) | `0.126 ± 0.031` | `3.016 ± 0.131` | `33.87 ± 1.23` | `2.16 ± 0.31` | `4.0 ± 1.4` | `193.2 ± 0.0` | `25 ± 0` |
| FedDRL-RSMA (fixed tau=16) | `0.116 ± 0.014` | `2.852 ± 0.284` | `32.22 ± 2.61` | `2.04 ± 0.20` | `7.7 ± 2.1` | `46.5 ± 0.0` | `6 ± 0` |
| **FedDRL-RSMA** | `0.083 ± 0.045` | `2.963 ± 0.207` | `34.38 ± 1.55` | `2.60 ± 0.43` | `6.9 ± 2.1` | `127.3 ± 29.2` | `16 ± 4` |

### Adaptive Meta-DQN τ vs. fixed aggregation intervals

| Aggregation policy | Utility ↑ | Total Comm. (MB) ↓ | UL Comm. (MB) ↓ | DL Comm. (MB) ↓ | Aggregations ↓ | Train Time (s) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Meta-DQN adaptive (proposed) | `0.296 ± 0.039` | `127.8 ± 28.8` | `64.0 ± 14.4` | `63.8 ± 14.4` | `17 ± 4` | `60.6 ± 3.4` |
| Fixed τ = 1 | `0.261 ± 0.018` | `772.1 ± 0.0` | `386.2 ± 0.0` | `385.9 ± 0.0` | `100 ± 0` | `170.0 ± 17.6` |
| Fixed τ = 2 | `0.373 ± 0.053` | `386.2 ± 0.0` | `193.2 ± 0.0` | `193.0 ± 0.0` | `50 ± 0` | `157.3 ± 3.1` |
| Fixed τ = 4 | `0.344 ± 0.051` | `193.2 ± 0.0` | `96.7 ± 0.0` | `96.5 ± 0.0` | `25 ± 0` | `120.6 ± 17.0` |
| Fixed τ = 8 | `0.315 ± 0.033` | `92.9 ± 0.0` | `46.5 ± 0.0` | `46.3 ± 0.0` | `12 ± 0` | `128.6 ± 2.8` |
| Fixed τ = 16 | `0.345 ± 0.055` | `46.5 ± 0.0` | `23.4 ± 0.0` | `23.2 ± 0.0` | `6 ± 0` | `89.2 ± 15.0` |
| Centralized DRL (full trajectories) | `0.240 ± 0.050` | `402.4 ± 0.0` | `16.5 ± 0.0` | `385.9 ± 0.0` | `100 ± 0` | `109.3 ± 14.8` |
| Round-robin Heuristic (no FL) | `0.108 ± 0.017` | `0.0 ± 0.0` | `0.0 ± 0.0` | `0.0 ± 0.0` | `0 ± 0` | `0.0 ± 0.0` |

## VI-C. Ablation Study

### (a) Actor-only federation vs. full-model federation

| Variant | Utility ↑ | SE ↑ | EE (Mbit/J) ↑ | AoI ↓ | Comm. (MB) ↓ |
|---|---:|---:|---:|---:|---:|
| Actor-only FL (proposed) | `0.296 ± 0.039` | `2.737 ± 0.185` | `33.01 ± 1.82` | `2.71 ± 0.63` | `127.8 ± 28.8` |
| Full-model FL (DQN + actor + critic) | `0.335 ± 0.061` | `3.069 ± 0.354` | `35.10 ± 3.07` | `2.83 ± 0.92` | `505.7 ± 37.6` |

### (b) Robustness and scalability (K ∈ {6, 8, 12}, speeds up to 140 km/h; freshness-oriented)

| Scenario | Method | Utility ↑ | SE ↑ | EE (Mbit/J) ↑ | AoI ↓ | QoS Viol. (%) ↓ |
|---|---|---:|---:|---:|---:|---:|
| default | FedDRL-RSMA | `0.083 ± 0.045` | `2.963 ± 0.207` | `34.38 ± 1.55` | `2.60 ± 0.43` | `6.9 ± 2.1` |
| default | FedDRL-NOMA | `0.129 ± 0.027` | `3.193 ± 0.150` | `38.54 ± 0.87` | `2.34 ± 0.12` | `9.3 ± 2.9` |
| default | FedDRL-RSMA (fixed tau=4) | `0.126 ± 0.031` | `3.016 ± 0.131` | `33.87 ± 1.23` | `2.16 ± 0.31` | `4.0 ± 1.4` |
| default | Centralized DRL | `0.080 ± 0.057` | `3.086 ± 0.164` | `35.50 ± 1.06` | `2.80 ± 0.64` | `6.3 ± 1.8` |
| default | Heuristic | `-0.027 ± 0.016` | `1.465 ± 0.012` | `14.98 ± 0.12` | `2.25 ± 0.00` | `0.3 ± 0.1` |
| K6_v120 | FedDRL-RSMA | `0.197 ± 0.060` | `3.031 ± 0.290` | `36.87 ± 4.33` | `1.23 ± 0.32` | `5.2 ± 2.8` |
| K6_v120 | FedDRL-NOMA | `0.211 ± 0.094` | `3.534 ± 0.591` | `40.63 ± 4.04` | `1.45 ± 0.56` | `4.8 ± 4.8` |
| K6_v120 | FedDRL-RSMA (fixed tau=4) | `0.196 ± 0.053` | `3.338 ± 0.390` | `38.13 ± 2.31` | `1.44 ± 0.52` | `5.6 ± 3.9` |
| K6_v120 | Centralized DRL | `0.136 ± 0.086` | `3.199 ± 0.359` | `36.80 ± 1.75` | `1.88 ± 1.00` | `2.5 ± 1.4` |
| K6_v120 | Heuristic | `0.025 ± 0.017` | `1.474 ± 0.015` | `15.07 ± 0.16` | `1.51 ± 0.01` | `0.5 ± 0.3` |
| K12_v120 | FedDRL-RSMA | `0.080 ± 0.054` | `3.276 ± 0.325` | `36.01 ± 3.39` | `3.53 ± 0.47` | `4.1 ± 1.8` |
| K12_v120 | FedDRL-NOMA | `0.098 ± 0.118` | `3.509 ± 0.464` | `41.37 ± 3.04` | `3.57 ± 0.73` | `7.2 ± 1.6` |
| K12_v120 | FedDRL-RSMA (fixed tau=4) | `0.098 ± 0.063` | `3.051 ± 0.310` | `34.31 ± 1.48` | `3.07 ± 0.64` | `6.5 ± 3.1` |
| K12_v120 | Centralized DRL | `0.094 ± 0.065` | `2.876 ± 0.580` | `32.99 ± 4.81` | `3.03 ± 1.17` | `6.2 ± 2.4` |
| K12_v120 | Heuristic | `-0.119 ± 0.045` | `1.369 ± 0.026` | `14.00 ± 0.26` | `3.93 ± 0.03` | `0.3 ± 0.1` |
| K8_v140 | FedDRL-RSMA | `0.085 ± 0.067` | `2.845 ± 0.169` | `33.58 ± 1.50` | `2.49 ± 0.42` | `8.8 ± 2.9` |
| K8_v140 | FedDRL-NOMA | `0.159 ± 0.100` | `3.452 ± 0.471` | `39.96 ± 3.37` | `2.30 ± 1.33` | `7.6 ± 2.4` |
| K8_v140 | FedDRL-RSMA (fixed tau=4) | `0.187 ± 0.066` | `3.051 ± 0.344` | `34.84 ± 2.25` | `1.52 ± 0.30` | `4.7 ± 4.0` |
| K8_v140 | Centralized DRL | `0.110 ± 0.197` | `3.251 ± 0.773` | `38.26 ± 7.08` | `2.66 ± 1.64` | `3.0 ± 1.4` |
| K8_v140 | Heuristic | `-0.027 ± 0.038` | `1.466 ± 0.023` | `14.99 ± 0.24` | `2.25 ± 0.00` | `0.2 ± 0.2` |
| K12_v140 | FedDRL-RSMA | `0.094 ± 0.044` | `2.812 ± 0.313` | `33.19 ± 2.64` | `2.99 ± 0.96` | `7.6 ± 5.2` |
| K12_v140 | FedDRL-NOMA | `0.055 ± 0.078` | `3.499 ± 0.623` | `40.48 ± 4.91` | `4.39 ± 2.55` | `9.7 ± 3.4` |
| K12_v140 | FedDRL-RSMA (fixed tau=4) | `0.050 ± 0.169` | `3.097 ± 0.550` | `35.29 ± 4.48` | `3.90 ± 1.99` | `4.6 ± 3.3` |
| K12_v140 | Centralized DRL | `-0.048 ± 0.159` | `2.628 ± 0.360` | `31.08 ± 2.62` | `4.80 ± 2.00` | `6.9 ± 3.6` |
| K12_v140 | Heuristic | `-0.119 ± 0.044` | `1.371 ± 0.025` | `14.03 ± 0.25` | `3.93 ± 0.03` | `0.2 ± 0.1` |

## VI-D. Discussion and Limitations

- **Adaptive aggregation:** Meta-DQN achieves utility `0.2957` vs. best fixed-τ utility `0.3726` (-20.65%).
- **Communication savings:** Adaptive τ uses `127.8 MB` vs. `772.1 MB` for τ = 1 (83.4% reduction) and vs. `402.4 MB` for Centralized DRL (68.2% reduction).
- **RSMA vs. NOMA (throughput):** FedDRL-RSMA utility `0.2957` vs. NOMA `0.4002` (-26.12%); mean uRLLC AoI `2.71` vs. `3.22` mini-slots.
- **RSMA vs. NOMA (energy):** FedDRL-RSMA utility `0.3819` vs. NOMA `0.4803` (-20.47%); mean uRLLC AoI `4.28` vs. `2.58` mini-slots.
- **RSMA vs. NOMA (freshness):** FedDRL-RSMA utility `0.0831` vs. NOMA `0.1293` (-35.69%); mean uRLLC AoI `2.60` vs. `2.34` mini-slots.
- **Scalability:** Freshness-oriented utility moves from `0.1968` (K=6) to `0.0797` (K=12) and `0.0938` at K=12, 140 km/h.

**Limitations.** Section VI of the source draft was empty; all simulation parameters not fixed in Sections III–V (RF chains, path-loss/shadowing, `β_0` reference, NR FBL blocklength mapping, circuit power constants, QoS thresholds, DRL hyperparameters, sketch normalization budgets, and round/episode counts) are explicit **[ASSUMPTION]** choices in `config.yaml` (see root `REPORT.md`). Calibration anchors are min/max-normalized per scenario from training-only calibration rollouts, so weighted utilities are comparable across methods within a scenario but should not be interpreted as absolute physical units across different vehicle counts/speed ranges. Centralized DRL is included as a full-trajectory-sharing reference rather than a strict mathematical upper bound.

## Generated Artifacts

- WSDM booktabs tables (best bold / second-best underlined): `results/tables/table{1..5}_*.{tex,md,csv}` and `all_tables.tex`
- Multi-panel figures with 95% CI: `results/figures/fig{1..6}_*.{pdf,png}`
- Compiled 8-page WSDM-style PDF (two-column, all tables & figures): `results/FedDRL_RSMA_Results.pdf` (rebuild: `python -m experiments.build_pdf`)
- Editable LaTeX source: `results/paper/FedDRL_RSMA_Experiments.tex`
- Flat summary CSV: `results/summary/summary.csv`
- Raw per-seed runs & frozen calibrations: `results/raw/`, `results/calibration/`
