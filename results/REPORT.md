# VI. Simulation Results and Discussion

> Auto-generated from `results/summary/summary.json` over **390 runs** (5 seeds: `[42, 43, 44, 45, 46]`). 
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
| Heuristic | `0.108 ± 0.042` | `1.465 ± 0.028` | `14.98 ± 0.29` | `2.25 ± 0.00` | `0.3 ± 0.2` | `0.0 ± 0.0` | `0 ± 0` |
| Centralized DRL | `0.240 ± 0.121` | `2.651 ± 0.303` | `33.17 ± 3.79` | `4.07 ± 2.07` | `5.8 ± 3.7` | `402.4 ± 0.0` | `100 ± 0` |
| FedDRL-NOMA | `0.400 ± 0.069` | `3.608 ± 0.294` | `41.73 ± 1.88` | `3.22 ± 2.45` | `9.0 ± 4.0` | `129.9 ± 61.5` | `17 ± 8` |
| FedDRL-RSMA (fixed tau=1) | `0.261 ± 0.043` | `2.781 ± 0.612` | `34.79 ± 7.65` | `4.01 ± 3.08` | `6.4 ± 3.0` | `772.1 ± 0.0` | `100 ± 0` |
| FedDRL-RSMA (fixed tau=4) | `0.344 ± 0.123` | `2.952 ± 0.778` | `34.52 ± 6.03` | `2.24 ± 0.80` | `5.9 ± 1.7` | `193.2 ± 0.0` | `25 ± 0` |
| FedDRL-RSMA (fixed tau=16) | `0.345 ± 0.132` | `2.953 ± 0.518` | `33.84 ± 3.39` | `2.21 ± 0.45` | `8.3 ± 4.6` | `46.5 ± 0.0` | `6 ± 0` |
| **FedDRL-RSMA** | `0.337 ± 0.130` | `3.192 ± 0.563` | `37.10 ± 5.39` | `3.21 ± 1.49` | `5.0 ± 7.4` | `159.2 ± 31.5` | `21 ± 4` |

#### Energy-oriented — (w_SE, w_EE, w_AoI) = (0.2, 0.6, 0.2)

| Method | Utility ↑ | SE (bps/Hz) ↑ | EE (Mbit/J) ↑ | uRLLC AoI (slots) ↓ | QoS Viol. (%) ↓ | Comm. (MB) ↓ | Aggregations ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heuristic | `0.137 ± 0.041` | `1.465 ± 0.028` | `14.98 ± 0.29` | `2.25 ± 0.00` | `0.3 ± 0.2` | `0.0 ± 0.0` | `0 ± 0` |
| Centralized DRL | `0.367 ± 0.143` | `2.813 ± 0.617` | `33.25 ± 6.03` | `3.62 ± 1.33` | `7.7 ± 7.6` | `402.4 ± 0.0` | `100 ± 0` |
| FedDRL-NOMA | `0.480 ± 0.113` | `3.392 ± 0.263` | `38.72 ± 1.25` | `2.58 ± 0.98` | `7.1 ± 4.1` | `171.6 ± 142.4` | `22 ± 18` |
| FedDRL-RSMA (fixed tau=1) | `0.395 ± 0.092` | `3.318 ± 0.314` | `36.27 ± 3.43` | `4.68 ± 2.33` | `5.5 ± 3.5` | `772.1 ± 0.0` | `100 ± 0` |
| FedDRL-RSMA (fixed tau=4) | `0.305 ± 0.131` | `2.537 ± 0.579` | `29.83 ± 4.43` | `4.16 ± 1.88` | `5.5 ± 5.5` | `193.2 ± 0.0` | `25 ± 0` |
| FedDRL-RSMA (fixed tau=16) | `0.434 ± 0.102` | `3.137 ± 0.340` | `36.19 ± 4.57` | `2.80 ± 0.64` | `9.7 ± 7.8` | `46.5 ± 0.0` | `6 ± 0` |
| **FedDRL-RSMA** | `0.396 ± 0.047` | `2.936 ± 0.644` | `34.50 ± 4.99` | `2.98 ± 1.31` | `4.2 ± 5.6` | `159.2 ± 31.5` | `21 ± 4` |

#### Freshness-oriented — (w_SE, w_EE, w_AoI) = (0.2, 0.2, 0.6)

| Method | Utility ↑ | SE (bps/Hz) ↑ | EE (Mbit/J) ↑ | uRLLC AoI (slots) ↓ | QoS Viol. (%) ↓ | Comm. (MB) ↓ | Aggregations ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heuristic | `-0.027 ± 0.038` | `1.465 ± 0.028` | `14.98 ± 0.29` | `2.25 ± 0.00` | `0.3 ± 0.2` | `0.0 ± 0.0` | `0 ± 0` |
| Centralized DRL | `0.080 ± 0.138` | `3.086 ± 0.397` | `35.50 ± 2.56` | `2.80 ± 1.55` | `6.3 ± 4.5` | `402.4 ± 0.0` | `100 ± 0` |
| FedDRL-NOMA | `0.129 ± 0.065` | `3.193 ± 0.362` | `38.54 ± 2.12` | `2.34 ± 0.29` | `9.3 ± 7.1` | `187.0 ± 130.6` | `24 ± 17` |
| FedDRL-RSMA (fixed tau=1) | `0.126 ± 0.159` | `2.799 ± 0.755` | `33.72 ± 6.62` | `1.97 ± 1.13` | `7.2 ± 9.1` | `772.1 ± 0.0` | `100 ± 0` |
| FedDRL-RSMA (fixed tau=4) | `0.126 ± 0.074` | `3.016 ± 0.318` | `33.87 ± 2.98` | `2.16 ± 0.75` | `4.0 ± 3.3` | `193.2 ± 0.0` | `25 ± 0` |
| FedDRL-RSMA (fixed tau=16) | `0.116 ± 0.034` | `2.852 ± 0.688` | `32.22 ± 6.31` | `2.04 ± 0.48` | `7.7 ± 5.1` | `46.5 ± 0.0` | `6 ± 0` |
| **FedDRL-RSMA** | `0.200 ± 0.038` | `3.104 ± 0.368` | `35.36 ± 2.41` | `1.45 ± 0.47` | `5.5 ± 4.9` | `159.2 ± 31.5` | `21 ± 4` |

### Adaptive Meta-DQN τ vs. fixed aggregation intervals

| Aggregation policy | Utility ↑ | Total Comm. (MB) ↓ | UL Comm. (MB) ↓ | DL Comm. (MB) ↓ | Aggregations ↓ | Train Time (s) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Meta-DQN adaptive (proposed) | `0.337 ± 0.130` | `159.2 ± 31.5` | `79.7 ± 15.7` | `79.5 ± 15.7` | `21 ± 4` | `138.3 ± 7.4` |
| Fixed τ = 1 | `0.261 ± 0.043` | `772.1 ± 0.0` | `386.2 ± 0.0` | `385.9 ± 0.0` | `100 ± 0` | `170.0 ± 42.7` |
| Fixed τ = 2 | `0.373 ± 0.128` | `386.2 ± 0.0` | `193.2 ± 0.0` | `193.0 ± 0.0` | `50 ± 0` | `157.3 ± 7.5` |
| Fixed τ = 4 | `0.344 ± 0.123` | `193.2 ± 0.0` | `96.7 ± 0.0` | `96.5 ± 0.0` | `25 ± 0` | `120.6 ± 41.1` |
| Fixed τ = 8 | `0.315 ± 0.079` | `92.9 ± 0.0` | `46.5 ± 0.0` | `46.3 ± 0.0` | `12 ± 0` | `128.6 ± 6.8` |
| Fixed τ = 16 | `0.345 ± 0.132` | `46.5 ± 0.0` | `23.4 ± 0.0` | `23.2 ± 0.0` | `6 ± 0` | `89.2 ± 36.4` |
| Centralized DRL (full trajectories) | `0.240 ± 0.121` | `402.4 ± 0.0` | `16.5 ± 0.0` | `385.9 ± 0.0` | `100 ± 0` | `109.3 ± 35.7` |
| Round-robin Heuristic (no FL) | `0.108 ± 0.042` | `0.0 ± 0.0` | `0.0 ± 0.0` | `0.0 ± 0.0` | `0 ± 0` | `0.0 ± 0.0` |

## VI-C. Ablation Study

### (a) Actor-only federation vs. full-model federation

| Variant | Utility ↑ | SE ↑ | EE (Mbit/J) ↑ | AoI ↓ | Comm. (MB) ↓ |
|---|---:|---:|---:|---:|---:|
| Actor-only FL (proposed) | `0.337 ± 0.130` | `3.192 ± 0.563` | `37.10 ± 5.39` | `3.21 ± 1.49` | `159.2 ± 31.5` |
| Full-model FL (DQN + actor + critic) | `0.335 ± 0.148` | `3.069 ± 0.857` | `35.10 ± 7.43` | `2.83 ± 2.23` | `505.7 ± 91.0` |

### (b) Robustness and scalability (K ∈ {6, 8, 12}, speeds up to 140 km/h; freshness-oriented)

| Scenario | Method | Utility ↑ | SE ↑ | EE (Mbit/J) ↑ | AoI ↓ | QoS Viol. (%) ↓ |
|---|---|---:|---:|---:|---:|---:|
| default | FedDRL-RSMA | `0.200 ± 0.038` | `3.104 ± 0.368` | `35.36 ± 2.41` | `1.45 ± 0.47` | `5.5 ± 4.9` |
| default | FedDRL-NOMA | `0.129 ± 0.065` | `3.193 ± 0.362` | `38.54 ± 2.12` | `2.34 ± 0.29` | `9.3 ± 7.1` |
| default | FedDRL-RSMA (fixed tau=4) | `0.126 ± 0.074` | `3.016 ± 0.318` | `33.87 ± 2.98` | `2.16 ± 0.75` | `4.0 ± 3.3` |
| default | Centralized DRL | `0.080 ± 0.138` | `3.086 ± 0.397` | `35.50 ± 2.56` | `2.80 ± 1.55` | `6.3 ± 4.5` |
| default | Heuristic | `-0.027 ± 0.038` | `1.465 ± 0.028` | `14.98 ± 0.29` | `2.25 ± 0.00` | `0.3 ± 0.2` |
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
| K12_v140 | FedDRL-RSMA | `0.013 ± 0.077` | `2.995 ± 0.493` | `35.80 ± 3.51` | `4.34 ± 1.74` | `7.7 ± 5.6` |
| K12_v140 | FedDRL-NOMA | `0.055 ± 0.078` | `3.499 ± 0.623` | `40.48 ± 4.91` | `4.39 ± 2.55` | `9.7 ± 3.4` |
| K12_v140 | FedDRL-RSMA (fixed tau=4) | `0.050 ± 0.169` | `3.097 ± 0.550` | `35.29 ± 4.48` | `3.90 ± 1.99` | `4.6 ± 3.3` |
| K12_v140 | Centralized DRL | `-0.048 ± 0.159` | `2.628 ± 0.360` | `31.08 ± 2.62` | `4.80 ± 2.00` | `6.9 ± 3.6` |
| K12_v140 | Heuristic | `-0.119 ± 0.044` | `1.371 ± 0.025` | `14.03 ± 0.25` | `3.93 ± 0.03` | `0.2 ± 0.1` |

## VI-D. Discussion and Limitations

- **Adaptive aggregation:** Meta-DQN achieves utility `0.3372` vs. best fixed-τ utility `0.3726` (-9.51%).
- **Communication savings:** Adaptive τ uses `159.2 MB` vs. `772.1 MB` for τ = 1 (79.4% reduction) and vs. `402.4 MB` for Centralized DRL (60.4% reduction).
- **RSMA vs. NOMA (throughput):** FedDRL-RSMA utility `0.3372` vs. NOMA `0.4002` (-15.75%); mean uRLLC AoI `3.21` vs. `3.22` mini-slots.
- **RSMA vs. NOMA (energy):** FedDRL-RSMA utility `0.3964` vs. NOMA `0.4803` (-17.45%); mean uRLLC AoI `2.98` vs. `2.58` mini-slots.
- **RSMA vs. NOMA (freshness):** FedDRL-RSMA utility `0.2001` vs. NOMA `0.1293` (+54.84%); mean uRLLC AoI `1.45` vs. `2.34` mini-slots.
- **Scalability:** Freshness-oriented utility moves from `0.1968` (K=6) to `0.0797` (K=12) and `0.0128` at K=12, 140 km/h.

**Limitations.** Section VI of the source draft was empty; all simulation parameters not fixed in Sections III–V (RF chains, path-loss/shadowing, `β_0` reference, NR FBL blocklength mapping, circuit power constants, QoS thresholds, DRL hyperparameters, sketch normalization budgets, and round/episode counts) are explicit **[ASSUMPTION]** choices in `config.yaml` (see root `REPORT.md`). Calibration anchors are min/max-normalized per scenario from training-only calibration rollouts, so weighted utilities are comparable across methods within a scenario but should not be interpreted as absolute physical units across different vehicle counts/speed ranges. Centralized DRL is included as a full-trajectory-sharing reference rather than a strict mathematical upper bound.

## Generated Artifacts

- WSDM booktabs tables (best bold / second-best underlined): `results/tables/table{1..5}_*.{tex,md,csv}` and `all_tables.tex`
- Multi-panel figures with 95% CI: `results/figures/fig{1..6}_*.{pdf,png}`
- Compiled 8-page WSDM-style PDF (two-column, all tables & figures): `results/FedDRL_RSMA_Results.pdf` (rebuild: `python -m experiments.build_pdf`)
- Editable LaTeX source: `results/paper/FedDRL_RSMA_Experiments.tex`
- Flat summary CSV: `results/summary/summary.csv`
- Raw per-seed runs & frozen calibrations: `results/raw/`, `results/calibration/`
