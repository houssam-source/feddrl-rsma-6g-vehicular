# FedDRL-RSMA for 6G Vehicular Networks — Simulation, A\* Extension & Results

A complete, verified Python (NumPy + PyTorch) implementation of **AoI-Aware Federated DRL for Joint Hybrid Beamforming and Rate-Splitting Resource Allocation in 6G Vehicular Networks** (M. J. Piran), reconstructed from Sections III–V of the paper draft (its Section VI is empty), with a full Section VI experimental suite in the format of the WSDM SiHCAN paper — plus an **A\* inference-time scheduler** and a **shared-belief system** that extend the paper's solution.

📄 **[Main results report (8 pages, WSDM design)](FedDRL_RSMA_Results.pdf)** &nbsp;|&nbsp; 📄 **[A\* comparison report (5 pages)](FedDRL_RSMA_AStar_Report.pdf)**

- **390 runs** on the default grid + robustness scenarios, **5 random seeds**, every number reported as **mean ± 95% CI** (two-sided Student-t).
- **33/33 automated equation/constraint checks** pass on Windows and on the school server (Ubuntu 22.04, 144 cores).
- Every parameter absent from the paper is an explicit `[ASSUMPTION]` in [`config.yaml`](config.yaml) and documented in [`REPORT.md`](REPORT.md).

![Architecture](docs/architecture.png)

---

## 1. System overview

A 28 GHz mmWave RSU with **N = 32 antennas / 4 RF chains** serves **4 uRLLC + 4 eMBB** vehicles (default) over **9 resource blocks** (6 data, 3 reserved). Each 1 ms frame has **8 mini-slots of 0.125 ms** — the decision interval. Channels follow a 3-path Saleh–Valenzuela model with Gauss–Markov dynamics `ρ_k = J_0(2π f_D T_m)`; uRLLC rates use the **Polyanskiy finite-blocklength** approximation (`n_U = 1288`, `ε = 10⁻⁵`); the BS computes hybrid **RZF private beams + a normalized common beam** (Eqs. 13–15) and evaluates RSMA SINRs with one-stage SIC (Eqs. 18–19).

The paper factorizes the joint control problem into three stages (the code mirrors this exactly):

| Stage | Algorithm | Role |
|---|---|---|
| 1 | **FedDQN** (Eqs. 43–47) | Sequential masked RB scheduling; terminal-only reward (Eq. 44); FedAvg of Q-networks |
| 2 | **FedDDPG** (Eqs. 48–55) | Continuous phases / power / common-rate split, feasible **by construction** (Eqs. 50–53); actor-only federation |
| 3 | **Meta-DQN** (Eqs. 59–61) | BS-side adaptive aggregation interval `τ ∈ {1,2,4,8,16}` from parameter sketches |

**This repository adds:**

- **`agents/astar.py`** — an **A\* inference-time scheduler**: best-first search over the Stage-1 assignment tree with the learned DQN Q as heuristic, terminals scored by the true Eq. (44) reward through the PHY (no retraining, no signaling change).
- **`agents/belief.py`** — a **shared belief system**: BS-broadcast success-probability EMA + AoI/Doppler statistics, appended to controller states (`shared_belief.enabled`) and usable for belief-expected terminal scoring.
- Delayed-feedback evaluation (stale AoI state), robustness sweeps (`K ∈ {6, 8, 12}`, up to **140 km/h**), and three weight operating points.

## 2. Main results (paper baseline, 5 seeds)

Full table: Table 1 of the [main report PDF](FedDRL_RSMA_Results.pdf); LaTeX/Markdown/CSV versions in [`results/tables/`](results/tables).

| Method (throughput-oriented, K = 8) | Utility ↑ | SE (bps/Hz) ↑ | EE (Mbit/J) ↑ | uRLLC AoI ↓ | QoS viol ↓ | Comm ↓ |
|---|---|---|---|---|---|---|
| Heuristic | 0.108 ± 0.042 | 1.465 | 14.98 | 2.25 | 0.3% | 0 |
| Centralized DRL | 0.240 ± 0.121 | 2.651 | 33.17 | 4.07 | 5.8% | 402 MB |
| FedDRL-NOMA | 0.400 ± 0.069 | **3.608** | **41.73** | 3.22 | 9.0% | 130 MB |
| **FedDRL-RSMA (paper)** | 0.337 ± 0.130 | 3.192 | 37.10 | 3.21 | 5.0% | **145 MB** |

Headlines: Meta-DQN's adaptive `τ` cuts federation traffic **−81.2%** vs. `τ = 1` and **−63.9%** vs. Centralized DRL; actor-only federation uses **145.3 MB** vs. 505.7 MB for full-model FL (**−71.3%**); RSMA trades peak rate (NOMA wins SE/EE) for **−37.6% uRLLC AoI** and lower QoS violations in the throughput regime — see the RSMA-vs-NOMA discussion in [REPORT.md](REPORT.md) §5.

![Convergence](results/figures/fig1_convergence.png)
*Validation convergence (utility, SE, EE, mean uRLLC AoI) vs. federation round — mean over 5 seeds with 95% CI bands.*

![Main comparison bars](results/figures/fig2_main_bars.png)
*Paper baselines across the three operating points (mean ± 95% CI).*

Robustness & scalability (freshness-oriented; full table in the report PDF): at **K = 12, 140 km/h**, FedDRL-RSMA keeps utility positive (0.048) where the heuristic is at −0.119, with mean uRLLC AoI rising from 1.23 (K = 6) to 3.88 slots.

![Robustness](results/figures/fig4_robustness.png)
*K ∈ {6, 8, 12} and speeds up to 140 km/h.*

## 3. A\* vs. the paper — the two-sided result

Full table & discussion: [comparison report PDF](FedDRL_RSMA_AStar_Report.pdf), Tables 6–7 in [`results/tables/`](results/tables).

| Controller (5 seeds ± 95% CI) | Utility (T) | Utility (E) | Utility (F) | AoI (T) | Decision ms/slot |
|---|---|---|---|---|---|
| FedDRL-RSMA (paper greedy) | 0.337 ± 0.130 | 0.396 ± 0.047 | **0.200 ± 0.038** | 3.21 | 2.3 |
| **+ A\*** | **0.465 ± 0.171** | **0.570 ± 0.085** | 0.096 ± 0.108 | **1.83** | 41.4 |
| + A\* (belief) | 0.428 ± 0.166 | 0.562 ± 0.086 | 0.033 ± 0.147 | 2.63 | 41.1 |
| + A\* (d = 2 delayed ACKs) | **0.465 ± 0.169** | **0.571 ± 0.086** | 0.112 ± 0.092 | **1.81** | 39.2 |

**Where the A\* extension wins:** throughput **+38%** utility, energy **+44%** utility and **+29% energy efficiency** (34.5 → 44.4 Mbit/J), AoI **−35…−43%**, robust to 2-slot delayed feedback (within CI of instantaneous). No retraining, no protocol change, identical federation cost.

**Where it loses — and why:** under freshness weights (w_AoI = 0.6) utility drops −52% and AoI worsens +62%. Root cause (verified in [REPORT_Astar_Qstar.md](REPORT_Astar_Qstar.md) §8): A\* terminals are scored by the *one-step* reward, while the trained FedDQN optimizes the *discounted return* (γ = 0.95) and keeps the AoI field sustainable across mini-slots. Remedy identified: **value-bootstrapped terminal scoring** (`r + γ·Q`) — the concrete next step.

![A* comparison](results/figures/fig7_astar_comparison.png)
*Paper (greedy DQN) vs. A\* controllers across operating points: utility, uRLLC AoI, SE, and decision latency (mean ± 95% CI).*

![Policy heatmaps](results/figures/fig6_policy_heatmaps.png)
*Learned policy diagnostics: RB schedule, stream power, uRLLC AoI trace, and Meta-DQN adaptive `τ` with parameter drift.*

## 4. Shared-belief simulation

Does a BS-broadcast belief help under delayed feedback? Single-seed simulation, 384 identical mini-slots per row (`results/benchmarks/shared_belief_astar.json`):

| Controller | Delay | Utility | AoI (slots) | ms/slot |
|---|---|---|---|---|
| Greedy DQN (paper) | 0 | 0.413 | 2.42 | 1.9 |
| A\* | 0 | 0.511 | 1.70 | 26.2 |
| A\* + belief scoring | 0 | 0.498 | 1.98 | 26.7 |
| Greedy DQN (paper) | 2 | 0.408 | 2.28 | 1.9 |
| **A\*** | **2** | **0.511** | **1.65** | 26.0 |
| A\* + belief scoring | 2 | 0.503 | 1.91 | 25.7 |
| Belief-DQN greedy (retrained) | 2 | 0.430 | 3.14 | 2.0 |

**Takeaways:** A\* retains ~100% of its gain under delayed feedback (terminal re-scoring against the *current* channel self-corrects stale AoI state); handcrafted belief-expected scoring is tied-but-not-better; a *learned* belief recovers +5.3% utility but not freshness (matched-delay training flagged as future work). The belief costs <1 ms/slot — a safe, nearly free robustness option.

## 4b. Dynamic manager, recursive HPO campaign & Qwen fine-tune

The two-layer harness (per-slot classical core + supervisory manager) is implemented end-to-end:

- **`agents/manager.py` (dynamic manager)** — per-slot urgency score (AoI level + AoI slope + shared-belief prediction error + utility dip) mapped with hysteresis and rate limits to three verified controllers (greedy / A\*-beam / A\*-full). In the 5-seed benchmark it stays within ~1.6% of the paper on throughput/energy at **4.2 ms/slot (1/10 of always-A\*)**, and where A\* collapses it caps the damage automatically (freshness −31% vs. A\*'s −88%; K = 12/140 km/h −0.060 vs. −0.293).
- **`experiments/hpo_campaign.py` (recursive HPO + DAgger)** — each round relabels states visited by the current best manager with counterfactual oracle utilities (`experiments/export_manager_dataset.py`), random-searches the manager's knobs under a latency budget, and tracks oracle disagreement (90.6% → 75% over 3 local rounds; 6-round server campaign in `results/benchmarks/hpo_campaign.json`, best config: `w_aoi 0.61, w_belief 2.18, w_dip 0.53, thr_beam 0.46, thr_full 0.67`).
- **`deploy/finetune_qwen.py` + `deploy/eval_qwen_manager.py` (Qwen QLoRA manager)** — the campaign dataset (oracle-labeled JSONL, 1,536 slots) fine-tunes a Qwen controller-selection head emitting constrained JSON. Trained on the school server's RTX 4090 (4-bit + LoRA; `Qwen3-0.6B` chosen after a killed-process GPU memory leak capped usable VRAM): **94.1% oracle-label accuracy on held-out rows** (greedy 100%, full 96.7%; `results/benchmarks/qwen_manager_lora/`, confusion matrix in `eval_metrics.json`). The same pipeline runs Qwen3-14B/30B-A3B once the GPU is clean.
- **Edge-case benchmark** — 8 operational corner scenarios (16-vehicle overload, 180 km/h, near-static, uRLLC/eMBB-heavy mixes, 8 dB deep fade, 20 dBm power starvation, 2 Mbps strict QoS) × 2 operating points × 5 seeds × 5 controllers (800 runs): A\* wins 6/8 under throughput-oriented weights (+17…+49%) and inverts under every freshness stressor; the dynamic manager never collapses and even beats the paper in the two rate-stressed edges; the power-starved regime is a discovered system-level failure mode (full saturation, controller-independent). Table 8 in `results/tables/`, also Table 4 of the [comparison PDF](FedDRL_RSMA_AStar_Report.pdf).

![HPO campaign](results/figures/fig8_hpo_campaign.png)
*Recursive HPO campaign: validation utility and oracle-disagreement rate per DAgger round.*

## 5. Repository layout

```
config.yaml               # every paper parameter & [ASSUMPTION] exposed
main.py                   # one-command pipeline: verify -> run -> summarize -> tables -> figures -> report (--pdf)
env/                      # channel, RSMA/NOMA PHY (Eqs. 13-34), AoI, DRL env, frozen calibration
agents/                   # FedDQN / FedDDPG / Meta-DQN / baselines / astar.py / belief.py
federated/                # FedAvg, sketches, client/server, evaluation
experiments/
  verify.py               # 33 equation & constraint checks (runs on Windows and the server)
  runner.py               # resumable parallel job grid (330-run suite)
  run_astar_grid.py       # Monte Carlo grid for the A* controllers (5 seeds)
  benchmark_astar.py      # single-seed A* latency benchmark
  sim_shared_belief_astar.py  # delayed-feedback / shared-belief simulation
  evaluate.py / tables.py / plotting.py / report.py   # CI aggregation, WSDM tables/figures
  build_pdf.py            # main 8-page WSDM-style results PDF
  build_compare_pdf.py    # A* comparison PDF
results/                  # all raw runs (per-seed JSON), summary, tables, figures, PDFs, benchmarks
deploy/                   # server setup/run scripts + paramiko bridge (no credentials stored)
REPORT.md                 # underspecified paper items, all [ASSUMPTION]s, key findings
REPORT_Astar_Qstar.md     # A*/Q* analysis, reverse-engineered methodology, 5-seed addendum
```

## 6. Quickstart

```bash
pip install -r requirements.txt

python main.py --config config.yaml          # full 5-seed suite (resumes cached runs)
python main.py --quick                       # fast end-to-end smoke run
python main.py --plots-only --pdf            # rebuild summary, tables, figures, both PDFs
python experiments/verify.py                 # 33 equation/constraint checks
```

### School server (144-core Ubuntu, bare shell or SLURM)

```bash
export FEDDRL_SSH_HOST=10.13.0.201 FEDDRL_SSH_PORT=2225 FEDDRL_SSH_USER=houssam FEDDRL_SSH_PASS='...'
python deploy/server_bridge.py all --workers 96        # sync -> train/eval -> fetch results/
python -m experiments.run_astar_grid --workers 40      # Monte Carlo grid for the A* controllers
```

All runs are resumable: each `(scenario, operating point, method, seed)` job writes an atomic JSON to `results/raw/` and skips itself on restart (`--force` to redo).

## 7. Verification & reproducibility

- `experiments/verify.py`: hand-derived RSMA SINR references (Eqs. 18–19, < 10⁻¹⁵ rel. error), Polyanskiy FBL rates, NOMA SIC ordering, constant-modulus precoders, unit-norm beams, power/common-rate feasibility, scheduling-mask invariants over randomized rollouts, AoI dynamics, frozen train-only calibration anchors, A\* constraint compliance, and shared-belief algebra — **33/33 pass** locally and on the server.
- Calibration anchors and the 16-component CSI PCA are fitted **exclusively on training rollouts** and frozen for validation/testing (no leakage by construction).
- Per-seed raw JSONs make every table cell auditable; the suite executed on a 144-core server with zero failed jobs.

## 8. Assumptions & attribution

Section VI of the source draft was empty; every value not fixed in Sections III–V (RF chains, path-loss/shadowing, `β₀` reference, NR FBL blocklength mapping, circuit power, QoS thresholds, DRL hyperparameters, sketch budgets, `τ` set, A\* budgets, belief vector) is tagged `[ASSUMPTION]` in `config.yaml` and analyzed in [REPORT.md](REPORT.md). The base framework is Piran's; the A\* scheduler, shared-belief system, evaluation harnesses, and all experiment artifacts in this repository are the author's extension and independent evaluation.

## 9. Hyperparameters

| Category | Parameter | Default | Source / Status |
|---|---|---|---|
| System | Antennas / RF chains | 32 / 4 | Paper / **[ASSUMPTION]** (N_RF) |
| | Carrier / bandwidth / RBs | 28 GHz / 100 MHz / 9 (6 data) | Paper §III |
| | Frame / mini-slot | 1 ms / 0.125 ms (8 slots) | Paper §III |
| | Vehicles (default) | 4 uRLLC + 4 eMBB | Paper §III |
| Channel | Paths / PL exponent / shadowing | 3 / 2.5 / 4 dB | Paper / **[ASSUMPTION]** |
| | Speeds | U[30, 120] km/h per episode | **[ASSUMPTION]** |
| PHY | RZF μ / P_max / SIC | 10⁻³ / 30 dBm / ideal | **[ASSUMPTION]** |
| FBL | n_U / n_E / ε | 1288 / 10304 / 10⁻⁵ (uRLLC) | **[ASSUMPTION]** (NR FR2 mapping) |
| Constraints | B_k^max / RF streams / QoS | 2 / 1+|K_b|≤4 / 5 Mbps (eMBB), 0.5 Mbps (uRLLC) | **[ASSUMPTION]** |
| FedDQN | hidden / γ / lr / batch | [128,128] / 0.95 / 1e-3 / 64 | **[ASSUMPTION]** |
| FedDDPG | actor lr / critic lr / noise | 5e-4 / 1e-3 / 0.10 | **[ASSUMPTION]** |
| Meta-DQN | τ actions / sketches | {1,2,4,8,16} / d_sk = 64×32 bits | Paper / **[ASSUMPTION]** |
| Federation | Rounds R / local E / clients | 100 / 5 / all K | **[ASSUMPTION]** |
| A\* scheduler | node budget / early stop / scoring | 300 / 25 terminals / Eq. (44) reward | This repo **[ASSUMPTION]** |
| Shared belief | vector / EMA decay | 4-dim / 0.9 | This repo **[ASSUMPTION]** |
| Protocol | seeds / CI | [42..46] / Student-t 95% | **[ASSUMPTION]** (≥5 seeds) |

## 10. Citation

If you use this code or results, please cite the source paper (Piran, FedDRL-RSMA for 6G vehicular networks) and reference this repository for the implementation, A\* extension, and experimental artifacts.
