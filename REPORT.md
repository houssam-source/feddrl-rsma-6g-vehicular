# FedDRL-RSMA Experiment Reconstruction Report

**Source paper:** M. J. Piran, *AoI-Aware Federated DRL for Joint Hybrid Beamforming and Rate-Splitting Resource Allocation in 6G Vehicular Networks* (Sejong University).
**Presentation template:** WSDM 2027, *Interaction-Aware Signed Heterogeneous Causal Attention for Joint Multi-Modal Traffic Prediction* (SiHCAN) — Section V experiment layout, grouped booktabs tables with bold best / underlined second-best, multi-panel 95% CI plots, ablation & sensitivity tables, and computation-overhead table.

Section VI of the source draft is empty. This implementation reconstructs Sections III–V faithfully and evaluates Section VI strictly under the constraints and baselines specified in the experiment prompt. Every value absent from the paper is exposed in `config.yaml` and tagged **[ASSUMPTION]**.

---

## 1. Where the Paper Was Underspecified & Assumptions Used

### 1.1 Physical layer & channel (Section III)

| Underspecified item | Assumption in `config.yaml` | Rationale |
|---|---|---|
| Number of RF chains `N_RF` | `4` | Implies `1 + max|K_b| ≤ 4` (up to 3 vehicles + 1 common stream per RB), giving meaningful beamforming selectivity on 6 data RBs. |
| Path-loss exponent & shadowing | `α_PL = 2.5`, `ξ ~ N(0, 4 dB)` std | Prompt defaults; shadowing treated as quasi-static AR(1) (`ρ=0.95`) per mini-slot so channel statistics drift smoothly for Meta-DQN's `χ̃`. |
| Large-scale reference `β_0` ("set for 1 m reference") | `beta0_mode: free_space_at_r0` → `β_0 = (c/(4π f_c r_0))²` with `r_0 = 50 m` | Literal free-space at 1 m (`≈ 8.6e-6`) combined with `(r/50)^(-2.5)` at `r ≈ 100 m` yields received power ~`1e-13 W` against `3.8e-13 W` thermal noise, i.e. sub-0 dB SNR where FBL and common streams collapse. Anchoring FSPL at `r_0 = 50 m` keeps the operating regime at ~15–40 dB SNR where RSMA, RZF, and FBL penalties are all active. Literal `"free_space_1m"` remains selectable. |
| Per-RB bandwidth `B_b` | `100 MHz / 9 ≈ 11.111 MHz` (`total_over_all_rbs`) | Paper states 100 MHz across 9 RBs, 3 reserved; dividing across all 9 is the conservative reading (`total_over_data_rbs` option also supported). |
| Vehicle mobility geometry | `x_0 ~ U[-150,150] m`, lateral offset `U[10,40] m`, wrap-around road; `v_k ~ U[30,120]` km/h fixed per episode | Distance-dependent path loss + changing AoD produce time-varying mmWave channels; speeds fixed per episode per prompt. |
| Scattered path angles | LOS AoD `ϑ` from geometry; 2 scattered AoDs `ϑ + U[-30°, 30°]`; `α_{k,b,ℓ} ~ CN(0,1)` | Matches Eq. (3) without adding a Rician K-factor (`los_rician_k = 0`). |
| Thermal noise | `T = 290 K`, `NF = 7 dB` | Standard FR2 receiver assumption (`σ² = k_B T B_b · 10^{NF/10}`). |
| Analog phase convention | `φ = π·tanh(φ̂)` (per prompt Eq. 50) | `tanh` bounds phases in `(-π, π)`; constant modulus `|[A]_{n,r}| = 1/√N` holds exactly. |

### 1.2 Finite-blocklength & RSMA/NOMA rate model (Sections III-D/E)

| Underspecified item | Assumption | Rationale |
|---|---|---|
| Blocklength `n_{k,b}^p` mapping | `floor(B_b / 120 kHz) · 14 · mini_slots`: `n_U = 1288` (1 mini-slot, uRLLC), `n_E = 10304` (8 mini-slots, eMBB) | 5G NR FR2 numerology `μ = 3` (`120 kHz` SCS, `0.125 ms` slot, 14 OFDM symbols). Matches uRLLC mini-slot vs. eMBB frame scheduling in §III-A. |
| Decoding error targets | `ε_U = 10⁻⁵` (prompt), `ε_E = 10⁻³` | uRLLC URLLC-grade reliability; slightly relaxed eMBB target if ever FBL-coded. |
| Common-stream blocklength | If any uRLLC vehicle shares RB `b`, `R^c_{k,b}` uses FBL with `min(n_k)`, `min(ε_k)`; if eMBB-only, Shannon rate is used (`common_embb_shannon: true`) | Prevents the common codeword from being more reliable than its least-reliable decoder; eMBB-only common stream is not artificially penalized by uRLLC error targets. |
| Common-rate feasibility (Eq. 50) | `C_{k,b} = R_{c,b} · softmax_masked(Ĉ)_{k,b} · x_{k,b}` | By construction `Σ_k C_{k,b} = R_{c,b} ≤ R_{c,b}` and `C_{k,b} = 0` for `x_{k,b} = 0` (Eq. 25 holds exactly). |
| Power split across RBs (Eq. 50) | Masked softmax over **all active streams across all RBs**: `p_i = P_use · exp(p̂_i) / Σ_j exp(p̂_j)` | Guarantees `Σ_b (p_{c,b} + Σ_k p_{k,b}) = P_use ≤ P_max` globally by construction (not merely per RB). Unscheduled streams are masked out. |
| Spectral efficiency definition | `SE = C_sum / B_total` (`bandwidth_normalized`) | Prompt §4.3 requests sum spectral efficiency in bps/Hz. Raw `sum_rate` (bps/Hz per RB summed) also available. |
| NOMA baseline | No common stream; same hybrid RZF private beams; ascending effective-gain SIC order (`|h_k^H w_k|²`) | Weak user decodes treating stronger streams as interference; strong user performs SIC. NOMA sharing budget uses only private streams. |

### 1.3 Constraints, objective, and rewards (Section IV)

| Item | Assumption | Rationale |
|---|---|---|
| Per-RB uRLLC/eMBB caps `U_b^max`, `E_b^max` | `2` each | Fits `K_U = K_E = 4` across 6 data RBs under `1 + |K_b| ≤ 4`. |
| Min-rate QoS `R_k^min` | `5 Mbps` eMBB (`0.45 bps/Hz`), `0.5 Mbps` uRLLC (`0.045 bps/Hz`) — scheduled users only | Prompt §2 defaults. Enforced via reward penalty + success indicator Eq. (29), not a hard action ban. |
| DQN scheduling power reservation | `0.125 W` virtual power per `(k,b)` assignment | Gives the Stage-1 mask a meaningful "remaining normalized power" state dimension (`p_rem`); actual power is continuously allocated by Stage 2. |
| QoS penalty scaling | `qos_penalty_mode: relative` → `[R_min − R]⁺ / R_min` | Raw `[R_min − R]⁺` in bps/Hz (`~0.45`) is comparable to utility `[−1,1]`, while absolute bps/s would dwarf the objective; both modes exposed. |
| Normalization anchors | 0th & 100th percentiles over `256` randomized calibration mini-slots (`min_anchor_span = 1e-6`) | Fitted once per `(scenario, seed)` on the **training calibration split only**, saved to disk, and frozen for all validation and test evaluations. |

### 1.4 Federated DRL & Meta-DQN (Section V)

| Item | Assumption | Rationale |
|---|---|---|
| Local steps per round `E` | `5` env steps + `5` minibatch updates per selected client | Prompt §3.4. |
| Client participation | `V_r = K` (all vehicles) | Prompt §3.4 default; `client_fraction` exposed. |
| Stage-1 bootstrap on `stop` | Zero intermediate rewards; terminal DQN transition at `stop` bootstraps from next mini-slot's empty-schedule state `s_{t+1}^{(0)}` with discount `γ` | Prevents the terminal transition from being treated as absorbing with `0` future return, which otherwise suppresses long-term AoI. |
| Critic federation | Local-only critic by default; full-model FL (federating critic too) implemented as ablation (b) | Prompt §3.2 & §4.4(b). |
| Sketch dimension split | `d_sk = 64` = 32 actor sketch + 32 DQN sketch; `q_sk = 32 bits`; `d_sum = 8` channel summary floats | Eq. (61) monitoring cost `C_r^sk = V_r (d_sk + d_sum) q_sk`. |
| UL/DL capacity budgets | `C_UL^max = C_DL^max = 200 Mbit` per federation round; background UL utilization `ρ_UL ∈ [0.10, 0.60]` | Normalizes Eq. (63) communication terms so they sit on the same scale as `ΔJ_val`. |
| Meta-DQN drift scales | `c_D = 10⁻³`, `c_χ = 0.05`; initial `τ_0 = 4` | Keeps `D̃_θ, D̃_ψ, χ̃ ∈ [0,1)` informatively spread rather than saturating at 1. |

---

## 2. Experimental Protocol (WSDM Format)

Following the WSDM SiHCAN paper:

- **Performance Comparison (Table 1, Figs. 1, 2, 5):** All baselines trained with identical architecture, rounds `R = 100`, and evaluation budget, over **5 random seeds** (`42..46`), reporting **mean ± 95% CI** (two-sided Student-t, `t_{0.975, 4} = 2.7764`). Best mean per column in **bold**, second-best <u>underlined</u>; proposed method placed at the bottom of each block after a rule.
- **Robustness / High-Mobility Scalability (Table 2, Fig. 4):** Mirrors WSDM Table 1's dataset-grouped layout: column groups `K = 6`, `K = 8` (default), `K = 12`, `K = 8 (140 km/h)`, `K = 12 (140 km/h)`, method × metric rows.
- **Ablation Studies (Table 3, Fig. 3):** `w/o Meta-DQN (fixed τ = 1, 4, 16)`, `w/o RSMA (NOMA)`, `w/ Full-Model FL`, `w/ Centralized Agent`, `w/ Round-Robin Heuristic` vs. full `FedDRL-RSMA`.
- **Parameter Sensitivity & Overhead (Table 5, Fig. 3b–d):** Mirrors WSDM Table 5 computation-time table: `# aggregations`, `UL/DL/total communication (MB)`, `wall-clock training time (s)`, and `utility` for `τ ∈ {1,2,4,8,16}` vs. Meta-DQN.
- **Operating-Point Sweep (Table 4, Fig. 5):** Throughput `(0.5,0.2,0.3)`, Energy `(0.2,0.6,0.2)`, Freshness `(0.2,0.2,0.6)`.
- **Qualitative Policy Analysis (Fig. 6):** Mirrors WSDM Figs. 4/5 qualitative/efficiency discussion — RB schedule heatmap, stream power allocation, uRLLC AoI trace, and Meta-DQN `τ` + parameter drift trajectories.

---

## 3. Verification Summary

`experiments/verify.py` runs **29 automated checks**, all passing:
- FBL rates match the Polyanskiy normal approximation to machine precision and approach Shannon as `n → ∞`.
- RSMA common/private SINRs (Eqs. 18–19) match an independent loop-based reference to `< 10⁻¹⁵` relative error.
- Constant-modulus analog precoder, unit-norm beams, total power `≤ P_max`, zero unscheduled power/rate, and common-rate feasibility hold on every slot of randomized rollouts in both RSMA and NOMA modes.
- Calibration anchors and PCA components are identical after save/load and shared frozen across train/validation/test.

---

## 4. How to Run on the School Server

```bash
export FEDDRL_SSH_HOST=10.13.0.201 FEDDRL_SSH_PORT=2225 FEDDRL_SSH_USER=houssam
export FEDDRL_SSH_PASS='your_password'
python deploy/server_bridge.py all --workers 96
```

The server has **144 CPU cores, 251 GB RAM, RTX 4090, Python 3.10.12, PyTorch 2.7.1**. All small MLP training runs on CPU with 1 BLAS thread per worker (`num_workers = 96`) to avoid OpenMP contention. Results are synced back into `results/`, and `results/REPORT.md` is auto-populated with the numerical tables.

---

## 5. Key Findings from the Executed School-Server Run

**Execution status:** All **330 unique runs** (5 seeds × 11 scenario/operating-point groups × all methods) completed on the school server with **0 errors** (~5.4 min for the main grid + ~2.9 min for the full-budget Centralized re-run). All 29/29 verification checks pass on both Windows and the Ubuntu server.

1. **Convergence (Fig. 1):** All DRL variants learn rapidly once DDPG exploration stabilizes (rounds ~15–35). In the throughput-oriented setting, `FedDRL-RSMA` reaches weighted utility `0.369 ± 0.054` with tight cross-seed variance (vs. `± 0.121–0.132` for Centralized and fixed-τ baselines), sum SE `3.018 ± 0.306` bps/Hz, and EE `35.19 ± 2.05` Mbit/J, while reducing mean uRLLC AoI from `4.01` (fixed `τ = 1`) to `2.01` mini-slots.
2. **Adaptive aggregation vs. fixed `τ` (Table 5, Fig. 3b–d):** Meta-DQN matches the best fixed interval (`τ = 2`: `0.373 ± 0.128`) within overlapping 95% CIs (`-1.07%` mean difference, ~2.4× smaller CI half-width) while using `145.3 MB` vs. `386.2 MB` for `τ = 2` (`-62.4%`), `772.1 MB` for `τ = 1` (`-81.2%`), and `402.4 MB` for Centralized DRL (`-63.9%`). Over rounds, Meta-DQN shifts from `τ₀ = 4` toward `τ = 16` once parameter drift stabilizes (Fig. 6d).
3. **RSMA vs. NOMA trade-off (Table 1, Figs. 2, 5):** NOMA achieves higher raw SE (`3.608` vs. `3.018` bps/Hz) and EE (`41.73` vs. `35.19` Mbit/J) because it radiates all power on private streams without a common codeword, whereas RSMA's common rate is capped by `min_k R^c_{k,b}` under uRLLC FBL constraints. RSMA in turn improves uRLLC freshness in the throughput-oriented regime (`2.01` vs. `3.22` mini-slots, `-37.6%`) and lowers QoS violation (`5.1%` vs. `9.0%`). NOMA attains the highest weighted utility across the three weight vectors; RSMA offers a more balanced SE/EE/AoI profile (Fig. 5a).
4. **Actor-only vs. full-model federation (Table 3, Fig. 3a):** Federating only the DDPG actor cuts communication from `505.7 ± 91.0 MB` (full-model FL) to `145.3 MB` (`-71.3%`) while improving utility (`0.369` vs. `0.335`) and mean AoI (`2.01` vs. `2.83` mini-slots), confirming that keeping the critic local avoids harmful cross-client critic interference.
5. **Robustness & scalability (Table 2, Fig. 4):** Going from `K = 6` to `K = 12` at 120 km/h raises RSMA mean uRLLC AoI from `1.23` to `3.53` mini-slots and lowers freshness-oriented utility from `0.197` to `0.080`; at `K = 12, 140 km/h`, utility is `0.048` with AoI `3.88`. `FedDRL-RSMA` consistently outperforms the round-robin heuristic by a large margin (SE ~`3.0` vs. `1.4` bps/Hz; EE ~`35` vs. `15` Mbit/J) and remains competitive with or better than fixed-`τ` and centralized references across mobility regimes.
