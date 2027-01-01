# UNIFIED AXIS-WAVE ARCHITECTURE — FULL BUILD, TRAINING & VERIFICATION BRIEF

You are a principal ML/systems research engineer implementing the full **AXIS-WAVE: Temporal-Aware, Arbitrated and Byzantine-Resilient UAV Sensing for 6G IoT Digital Twins** architecture on the school HPC server.

Work autonomously, incrementally, and scientifically. Never fabricate numbers, never silently skip a failing test, and never claim simulated data is real field data. Every claim in the final report must be backed by a reproducible artifact, a passing invariant test, or an explicitly logged limitation/negative result.

---

## 0. OPERATING ENVIRONMENT & HARD ENGINEERING RULES

- **Target workspace:** `~/embodied_sensing` (inspect first; do not assume git is installed — do not rely on `git` commands or remote network access).
- **Expected hardware & stack:** 144-core CPU, 251 GB RAM, NVIDIA RTX 4090, Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, PyTorch 2.7.1+cu126. Detect GPU, CPU cores, installed libraries (`transformers`, `peft`, `bitsandbytes`, `torchvision`, `PIL`/`cv2`, `sklearn`, `matplotlib`, `pytest`) at startup and adapt cleanly.
- **Offline-safe discipline:** Assume no internet access (do NOT fail or hang trying to `pip install` or pull HuggingFace weights over the network). Check local caches (`~/.cache/huggingface`, existing repo checkpoints, existing `manager/finetune_qwen.py` model paths) first. Log explicitly what pretrained vs. locally trained weights were used.
- **Non-invasive additive architecture:**
  - Do **NOT** modify or break existing `sim/*.py`, `manager/*.py`, `config.yaml`, `paper/`, or `results/*.json`.
  - Keep `python3 -m sim.verify` passing **5/5** before and after your build.
  - Place all new unified code cleanly under `awhs_unified/` (modular package), tests under `tests/unified/`, configs in `config_unified.yaml`, raw outputs in `results/unified/`, figures in `results/unified/figs/`, and the final report in `UNIFIED_AXIS_WAVE_REPORT.md`.
- **Real-data & provenance discipline (NON-NEGOTIABLE):**
  - At startup, scan `~/embodied_sensing` and common data directories on the server for any real visual frames/videos, RF/IQ/CSI/RSS logs, or UAV telemetry logs.
  - Every generated JSON/CSV artifact MUST contain a `meta` block with:
    `{run_id, timestamp_utc, code_sha256, seed, n_trials, hardware, cuda_available, versions: {python, numpy, torch}, data_provenance, wall_time_s, assumptions}`.
  - Tag `data_provenance` strictly as one of: `"real_dataset"`, `"physics_simulated_digital_twin"`, `"adversarial_injected"`, or `"committed_repo_artifact"`. **Never** label simulated/rendered digital-twin observations as "real UAV video/RF data."
  - If real datasets exist on disk, evaluate on them as the primary or companion track; if none exist on disk, build the full **real-modality ingestion pipeline** (capable of reading real video/images, RF traces, and UAV telemetry logs out of the box) AND run the experiments on a **physics-grounded multi-modal Digital Twin generator** (spatial-temporal rendered camera views of blockage/LoS/scatterers + physics-derived 6G mmWave RF channels + 3D UAV kinematics/telemetry), clearly tagged `"physics_simulated_digital_twin"`.
- **Zero-leakage ML discipline:**
  - Split all datasets strictly by **scenario and random seed** into `train / val / test` before fitting **any** model: CNN/ViT feature encoder, Temporal Transformer, confidence calibrator, **PCA projection matrix**, RL scheduler, or Qwen3 QLoRA adapter.
  - Never fit PCA, scalers, temperature scaling, or policy thresholds on test episodes.
- **Programmatic reporting only:**
  - Every table and chart in `UNIFIED_AXIS_WAVE_REPORT.md` MUST be emitted programmatically by `awhs_unified/eval/build_unified_report.py` directly from `results/unified/*.json` and `*.csv`. Zero hand-typed experimental numbers.
- **Deterministic concurrency:**
  - Use `numpy.random.SeedSequence` / explicit per-seed workers when parallelizing CPU sweeps across cores so results are bit-reproducible independent of worker count.
  - Always implement and run a `--smoke` mode (<2 min, 2 seeds, tiny steps) to verify end-to-end wiring and all unit tests before launching full multi-seed + GPU runs.

---

## 1. PRE-BUILD AUDIT (PHASE 0 — RUN FIRST)

Before writing pipeline code, inspect and log to `results/unified/audit.json`:
1. Existing repo modules and exact APIs: `config.yaml`, `sim/common.py`, `sim/fusion.py`, `sim/trust.py`, `sim/world.py`, `sim/verify.py`, `manager/protocol.py`, `manager/finetune_qwen.py`, `manager/eval_closed_loop.py`.
2. Existing AWHS Phase-1 artifacts if present (`sim/axis_wave/`, `results/axis_wave/`, `AXIS_WAVE_RESULTS.md`).
3. Existing committed benchmarks (`results/robustness.json`, `results/benchmark.json`, `results/overhead.json`, `results/consistency.json`, `results/manager_eval.json`, `results/manager_dataset.jsonl`).
4. Hardware & library check: RTX 4090 VRAM/CUDA status, available CPU cores, installed packages, cached local Qwen3-0.6B weights/tokenizer, local real multi-modal datasets if any.
5. Re-run `python3 -m sim.verify` and record the 5/5 baseline check.

---

## 2. TARGET SYSTEM ARCHITECTURE (100% COVERAGE OF THE DIAGRAM)

Build a clean, modular Python package `awhs_unified/` implementing **all 6 top-layer pipeline blocks + Output Layer + the AXIS-WAVE Coordination & Optimization feedback loop** with explicit typed dataclasses (`awhs_unified/schemas.py`) and a single source-of-truth config (`config_unified.yaml`).

### Package Layout
```text
awhs_unified/
├── schemas.py                  # Typed contracts between every stage
├── config.py                   # Loader + validator for config_unified.yaml
├── inputs/
│   ├── base.py                 # MultiModalObservation (video, rf, telemetry, timestamps, AoI)
│   ├── real_loaders.py         # Real video/image, RF/CSI/RSS, UAV telemetry CSV/JSONL loaders
│   ├── twin_multimodal.py      # Physics-grounded multi-modal Digital Twin generator
│   └── attacks.py              # Adversarial corruptions (spoof, replay, jamming, GPS drift, dropout)
├── features/
│   ├── visual_encoder.py       # Block 1a: CNN / lightweight ViT (PyTorch, GPU/CPU)
│   ├── rf_processor.py         # Block 1b: Signal processing (SNR/RSRP, delay spread, FFT/STFT, EM residual)
│   ├── telemetry_encoder.py    # Block 1c: Kinematics, link/energy, clock/AoI, motion consistency
│   └── extractor.py            # Block 1: Multi-modal vectorization -> FeatureBundle F_t (dropout-safe)
├── temporal/
│   ├── time_align.py           # Asynchronous timestamp alignment + explicit AoI calculation
│   └── transformer.py          # Block 2: Causal Temporal Transformer over window [t-L+1..t] -> H_t
├── confidence/
│   ├── similarity.py           # Block 3a: Cross-modal & spatio-temporal similarity function
│   ├── calibration.py          # Temperature scaling / isotonic calibration + ECE/Brier audit
│   └── scorer.py               # Block 3: Confidence equation C_t, physical consistency, anomaly flags
├── arbitration/
│   ├── fusion_ds.py            # Block 4a: Strictly associative 5-slot dead-sink DS conjunctive operator
│   ├── line_cap.py             # Block 4b: Hierarchical cap (per-line kappa + line-quorum cap)
│   └── arbiter.py              # Block 4: AoI freshness check + physics veto + dual quorum -> B_t
├── manager/
│   ├── protocol.py             # Structured action schema (plan/select/request/decide) + fast-path router
│   ├── data_gen.py             # Leakage-free rollout dataset exporter (teacher-labeled)
│   ├── train_qlora.py          # Block 5: Real Qwen3-0.6B QLoRA fine-tuning on RTX 4090
│   └── inference.py            # Block 5: Low-latency QLoRA inference + deterministic fallback
├── compression/
│   └── pca_codec.py            # Block 6: Train-only PCA + incremental/quantized Pareto benchmark
├── coordination/
│   ├── axis_clustering.py      # Dynamic axis-line clustering (greedy farthest-anchor + PCA-ray + hysteresis)
│   ├── wave_scheduler.py       # Unified wavefront clock (probes + tx) + contextual Q-learner / baselines
│   ├── gated_federation.py     # Movement + KL-gated line summary push controller
│   └── beam_control.py         # Receiver-steered mmWave directional beam alignment + pointing cost
├── twin/
│   ├── digital_twin.py         # Output layer: Execute Actions, Update Digital Twin, state drift tracking
│   └── monitor.py              # Structured per-stage latency, energy, AoI, safety, GPU/CPU profiler
└── eval/
    ├── run_experiments.py      # Full reproducible runner (A0–A11 + stress/adversarial + E6/E8)
    ├── build_unified_report.py # Reads ONLY results/unified/*.json -> generates tables & figures
    └── viz.py                  # Publication-ready matplotlib (or dependency-free SVG fallback) plots
```

---

## 3. STAGE-BY-STAGE TECHNICAL SPECIFICATIONS

### Input Layer — Multi-Modal Data (`awhs_unified/inputs/`)
- Each agent $i$ at step $t$ produces a synchronized `MultiModalObservation`:
  1. **Video (Visual Feed):** Real image/frame tensor `(C, H, W)` (ingested from real video/image files if present on disk, or rendered from a physics-grounded multi-UAV top-down/oblique Digital Twin camera view showing LoS lanes, blockage waves, scatterers, and agent pose).
  2. **RF / Channel (Signal Data):** Real RF trace if available, or physics-grounded 6G mmWave channel sample (path loss, blockage shadowing, multipath Rician/Rayleigh fading, Doppler, SNR/RSRP vector, subcarrier/spectral profile).
  3. **UAV Telemetry (Position, Status):** `(x, y, z)`, velocity/heading, battery/energy remaining, radio link quality, sensor health, hardware clock $t_{\text{gen}}$ vs. arrival time $t_{\text{rx}}$.
- **Adversarial suite (`attacks.py`):** Support composable attacks at weight fraction $\beta$:
  - Classic Byzantine claim inversion (`los` ↔ `blocked`)
  - **Cross-modal spoofing** (e.g., spoofed RF RSS while visual feed shows blocked, or vice versa)
  - **Stale-frame replay attacks** (re-broadcasting old valid frames/RF with forged fresh timestamps — telemetry/visual-drift & AoI cross-checks must catch this!)
  - **Telemetry/GPS drift & Sybil position spoofing** (multiple fake drones claiming distinct positions along an axis line)
  - **Whole-line capture** (capturing entire spatial axis lines, not just random scattered nodes)
  - **Channel/network faults** (random packet drops, burst outages, partition splits, agent churn).

### Block 1 — Feature Extraction ($F_t$) (`awhs_unified/features/`)
- **Visual branch (`visual_encoder.py`):** Implement BOTH a lightweight PyTorch **CNN** (e.g., compact ResNet/ConvNeXt-style encoder) and a lightweight **ViT** option, selectable via `config_unified.yaml`. Train/evaluate on the training split to predict per-agent local link-state logits + calibrated visual embeddings $f_t^{\text{vis}}$. Measure exact GPU and CPU inference latency (ms).
- **RF / Signal Processing branch (`rf_processor.py`):** Extract physically meaningful signal features (mean/var SNR & RSRP, spectral centroid/band energy via FFT, temporal fading variance, estimated path-loss exponent, residual against the physics EM propagation model) → $f_t^{\text{rf}}$.
- **Telemetry branch (`telemetry_encoder.py`):** Encode normalized position/velocity, inter-step motion plausibility, battery fraction, and raw AoI $\Delta t_i = t_{\text{rx}} - t_{\text{gen},i}$ → $f_t^{\text{tel}}$.
- **Vectorization (`extractor.py`):** Project each modality into a common embedding dimension, compute modality-missing masks (so single-modality dropout degrades gracefully rather than crashing), and assemble feature vector $F_t$ + per-modality embeddings.

### Block 2 — Temporal Embedding ($H_t$) (`awhs_unified/temporal/`)
- **Time Alignment (`time_align.py`):** Align asynchronous video/RF/telemetry observations onto the decision slot clock, explicitly tracking time skew and computing true **Age of Information** $\text{AoI}_i(t) = t - t_{\text{gen},i}$.
- **Temporal Encoder (`transformer.py`):** Implement a lightweight PyTorch **Temporal Transformer Encoder** over a sliding history window of length $L$ (e.g., $L=8$):
  - **CRITICAL CAUSALITY RULE:** During online execution, enforce a **strict causal attention mask** (observing only $[t-L+1, \dots, t]$, NEVER future frames $t+1$ — avoid future leakage; note in the report that $t-1, t, t+1$ in the conceptual diagram represents temporal context indexing across consecutive steps).
  - Inject continuous **AoI Positional Encoding** (encoding both step index and explicit $\text{AoI}_i$) plus agent/line identity embeddings.
  - Output temporal feature $H_t$, temporal volatility/drift metric, and local temporal prediction.
  - Compare directly against a memoryless baseline (`−TemporalTransformer` ablation) on dynamic blockage-wave worlds and stale/replay attacks.

### Block 3 — Similarity & Confidence ($C_t$, Anomaly Flags) (`awhs_unified/confidence/`)
- **Similarity Function (`similarity.py`):** Compute:
  1. **Cross-modal agreement similarity** between visual, RF, and telemetry-implied states.
  2. **Vantage-neighbor similarity** between agent $i$'s temporal feature $H_{i,t}$ and neighboring agents sharing the same spatial axis line / line-of-sight corridor (cosine similarity + Mahalanobis distance).
  3. **Temporal consistency** between predicted next-state embedding and observed $H_{i,t}$ (key detector for replay attacks).
- **Confidence Equation (`scorer.py`):** Implement an explicit, documented confidence formula:
  $$C_{i,t} = \sigma\!\left(\alpha_0 + \alpha_1 \cdot \text{cert}_{\text{cal}}(p_{i,t}) + \alpha_2 \cdot S_{\text{cross-modal}} + \alpha_3 \cdot S_{\text{neighbor}} + \alpha_4 \cdot e^{-\lambda \cdot \text{AoI}_{i,t}} - \alpha_5 \cdot A_{\text{phys}}(i,t)\right)$$
  where $\text{cert}_{\text{cal}}$ is **temperature-calibrated** certainty (fit on `val` split only) and $A_{\text{phys}}$ is the physics-consistency violation score.
- **Anomaly Flags:** Emit discrete, auditable flags per agent/slot: `physics_violation`, `cross_modal_mismatch`, `replay_stale`, `neighbor_outlier`, `telemetry_impossible`, `sybil_cluster_anomaly`.
- **Calibration Audit (`calibration.py`):** Report **Expected Calibration Error (ECE)**, Brier score, and reliability curves before vs. after temperature scaling.

### Block 4 — Age-of-Information & Trust Arbitration ($B_t$) (`awhs_unified/arbitration/`)
- **Associative Dead-Sink DS Conjunctive Fusion (`fusion_ds.py`):**
  - **Fix the Phase-1 V1 structural bug cleanly and additively** (do NOT edit `sim/fusion.py`):
  - Implement a 5-slot mass vector `(los, blocked, scatterer_moved, unknown, conflict_sink)` where:
    - Identical hypotheses intersect normally;
    - `unknown` acts strictly as open-world ignorance ($\Omega \cap h = h$);
    - Disjoint concrete hypotheses (`los` $\cap$ `blocked`, etc.) route conflict mass into `conflict_sink`, which is an **absorbing dead sink** (`conflict_sink` $\cap$ anything = `conflict_sink`, NEVER reviving into a concrete hypothesis).
  - Expose clean wrappers (`tally_ds`, `combine_conjunctive_ds`, `decide_ds`) where `conflict_sink` feeds directly into the escalation/abstain/probe signal.
  - **Hard Invariant Test:** Over $\ge 5{,}000$ random mass triples AND edge cases (all-vetoed, empty lines, single line, ties), assert associativity and commutativity residual `< 1e-12`.
- **Hierarchical Two-Level Cap (`line_cap.py`):**
  - **Fix the Phase-1 V2 whole-line capture exploit:**
  - Level 1: Apply the per-fingerprint / per-axis-line influence cap ($\kappa = 0.25$).
  - Level 2 (**Line-Quorum Cap**): Detect when multiple lines simultaneously saturate at the $\kappa$ ceiling ($\lceil \beta L \rceil$ captured lines); bound the combined contribution of ceiling-saturated lines to at most $(1 - \kappa)$ (proportionally scaling or triggering physics-quorum abstain/probe when honest weight cannot safely sustain acceptance).
  - Also incorporate dynamic trust reputation (`sim/trust.py` style EMA updates with physics penalties and cold-start bootstrap).
- **Arbitration Output (`arbiter.py`):** Produce `ValidatedBelief` $B_t$ carrying: fused mass vector, conflict-sink mass, physics-consistent weight fraction (`pcw`), dual-quorum status ($\tau=0.6$, $\phi=0.4$), freshness summary, vetoed agent list, anomaly breakdown, and escalation recommendation.

### Block 5 — Qwen3 Decision Manager (QLoRA) (`awhs_unified/manager/`)
- **Strict Reflex vs. Deliberative Separation:**
  - **Tier-0 Reflex (<1 ms)** and clear-margin Tier-1 decisions execute on the deterministic fast-path (never wait on LLM inference).
  - **Deliberative Tier-2/3 Manager:** Invoke the QLoRA-adapted **Qwen3-0.6B** (matching existing `manager/finetune_qwen.py` & `manager/protocol.py` conventions) on contested/thin-margin/high-conflict/high-anomaly events.
- **Structured Decision Interface (JSON-validated):**
  1. `plan_mission`: target spatial zones / wavefront sweep priority
  2. `select_agents`: top-information, high-trust, fresh agents/lines to query
  3. `request_more_observations`: targeted active-sensing probes
  4. `decide`: `ACCEPT | PROBE | ABSTAIN`
- **Real QLoRA Training & Evaluation (RTX 4090 GPU — closes E6 OOD too!):**
  - Export a fresh leakage-free dataset from unified pipeline rollouts (`train`/`val`/`test` split by unseen scenarios + seeds), plus build an **explicit Out-of-Distribution (OOD) test suite** (unseen fault combinations: combined Byzantine + stale replay + weak prior $p_d=0.6$ + burst link drops + high-speed topology drift).
  - Fine-tune Qwen3-0.6B with **QLoRA (4-bit NF4 + bf16 LoRA adapters)** on the RTX 4090 (bf16, gradient checkpointing, cosine LR, early stopping on `val` loss, checkpoint saved under `results/unified/qwen_qlora_ckpt/`). If local Qwen3-0.6B weights cannot be found offline, check existing `manager/` checkpoints and log the blocker explicitly instead of faking results.
  - Evaluate head-to-head against the handcrafted rule AND the existing `results/manager_eval.json` on: ID accuracy, **OOD accuracy**, recovery rounds, action agreement, JSON schema validity %, and wall-clock latency (p50/p95/p99 ms).
  - Implement automatic timeout/budget fallback to the handcrafted rule so latency never breaches the deliberative budget (20 ms target — measure and report honestly if actual LLM latency exceeds 20 ms!).

### Block 6 — PCA Compression (`awhs_unified/compression/`)
- Fit PCA ($W_k$, mean) **strictly on the training split** of feature/temporal representations ($F_t / H_t$) across target retained-variance levels (`80%, 90%, 95%, 99%`) and explicit dimensions ($d \in \{4, 8, 16, 32, 64\}$).
- Evaluate on the held-out test split:
  - Compression ratio & exact **bytes per update** (float32 and float16/int8 quantized payloads);
  - Reconstruction MSE, cosine similarity retention, and **downstream twin belief error / fusion accuracy / FA impact**;
  - Encoding/decoding CPU latency + projection-matrix memory footprint;
  - Benchmark against Incremental/Randomized PCA and uniform scalar quantization baselines so PCA's true Pareto frontier is quantified, not assumed.

### Output Layer — Execution, Digital Twin Update & Monitoring (`awhs_unified/twin/`)
- **Closed-loop Digital Twin (`digital_twin.py`):** Run multi-round (40-round) spatially correlated blockage-wave episodes where executed actions (rerouting, beam steering, targeted probes, agent selection) feed back into the twin state. Track:
  - Twin belief accuracy & world AoI;
  - Twin state consistency error across distributed line caches;
  - Recovery rounds after persistent attack onset (e.g., round 12);
  - Live performance telemetry (`monitor.py`): per-stage latency breakdown (ingestion, CNN/ViT, Temporal Transformer, arbitration, QLoRA, PCA, comms), message count/frame, bytes/frame, coordination energy (J/frame), and GPU VRAM/utilization.

### AXIS-WAVE Coordination & Optimization Layer (Feedback Loop) (`awhs_unified/coordination/`)
1. **Hierarchical Coordination (`axis_clustering.py`, `gated_federation.py`):**
   - Dynamic axis-line clustering (vectorized greedy farthest-anchor + $k$-NN PCA-ray + hysteresis refresh every $C$ frames + singleton fallback), logging cluster churn and refresh latency.
   - **Movement + KL-Gated Federation:** Push a line's summary only when movement exceeds threshold OR $\text{KL}(m_L(t) \,\|\, m_{L,\text{pushed}}) > \varepsilon_{\text{KL}}$; quantify push reduction %, staleness (rounds since push), and decision mismatch %.
2. **Communication Control (`beam_control.py`, `wave_scheduler.py`):**
   - **Receiver-Steered Beam Alignment (fixes Phase-1 V6 failure):** Steer each directional mmWave lobe toward the **receiver / fusion point** (NOT blindly along the traffic-lane axis!). Sweep half-power beamwidth $\theta_{3\text{dB}} \in \{4^\circ, 8^\circ, 12^\circ\}$ and antenna gain $G_a$, explicitly charging per-re-cluster pointing/alignment overhead; report delivery %, energy/frame, and sensitivity vs. both omnidirectional AND the broken axis-aligned baseline.
   - **Adaptive Wave + RB Scheduling:** One wavefront clock drives both sensing probe priority and line transmission order; benchmark a contextual Q-learner scheduler against round-robin, random, and (if sibling FedDQN code is present locally) FedDQN — reporting honestly if any complex learner underperforms within the compute budget.
3. **Robustness & Reliability:** Explicit fault-injection tests for agent dropout (10–40%), sudden network partition (verifying Tier-0/Tier-1 local survival when cloud link dies), re-clustering storms under high mobility, and single-line / multi-line capture.

---

## 4. EXPERIMENTAL MATRIX & ABLATIONS (PHASE 6 — REAL RUNS ONLY)

Run all experiments via `awhs_unified/eval/run_experiments.py`, saving raw JSON + CSV per experiment under `results/unified/`. Use seeds `1..15` for final evaluations (run `--smoke` with 2 seeds first to verify everything cleanly).

### Core Ablation Ladder (proving every single block in the architecture earns its cost)
Run each ablation on the same closed-loop Digital Twin scenarios (`clean`, `beta=0.2`, `beta=0.4`, `correlated`, `replay_stale`, `modality_dropout`):
- **A0 — Committed Core Baseline:** Reference numbers from committed `results/benchmark.json` & `robustness.json` (do not overwrite).
- **A1 — Full Unified AXIS-WAVE:** All 6 pipeline blocks + receiver-steered beams + KL/movement gating + line-quorum cap + QLoRA manager + PCA.
- **A2 — `−Visual/CNN-ViT`:** RF + Telemetry only (quantifies visual pipeline accuracy gain vs. latency/FLOPs cost).
- **A3 — `−TemporalTransformer`:** Memoryless single-step $F_t$ only (quantifies temporal encoding + AoI embedding gain).
- **A4 — `−ConfidenceCalibration`:** Uncalibrated raw scores (quantifies ECE and adversarial/replay degradation).
- **A5 — `−DeadSinkFix`:** Original non-associative DS operator vs. `+DeadSink` (quantifies associativity and hierarchical-vs-flat discrepancy).
- **A6 — `−LineQuorumCap`:** Per-line $\kappa$-cap only vs. two-level `+LineQuorumCap` under `scatter`, `single_line`, and `multi_line` attacks ($\beta \in \{0.2, 0.3, 0.4, 0.45, 0.5\}$).
- **A7 — `−QwenQLoRA`:** Handcrafted fast/deliberative policy vs. `+QwenQLoRA` on **ID and OOD** suites (closes E6).
- **A8 — `−PCA` Pareto Sweep:** Uncompressed vs. PCA at `{80%, 90%, 95%, 99%}` retained variance (bytes/frame vs. twin belief error & FA).
- **A9 — Beam Alignment Comparison:** Omnidirectional vs. broken axis-aligned vs. receiver-steered ($\theta_{3\text{dB}} \in \{4^\circ, 8^\circ, 12^\circ\}$).
- **A10 — `−MovementKLGating`:** Ungated per-frame pushes vs. movement+KL-gated federation (push savings, staleness, decision mismatch).

### Mandatory Safety, Stress & Reproducibility Tests
- **S1 — Core & Unified Robustness Sweep:** $\beta \in [0.0, 0.5]$ step $0.05$ (11-point sweep, 15 seeds × 400 trials or logged reduced budget if compute-bound), reporting both exact 11-point curves and the 5-point paper grid ($\beta \in \{0.10, 0.20, 0.30, 0.40, 0.50\}$) programmatically indexed directly from JSON.
- **S2 — Exact E8 Regime Test (fixing Phase-1 under-powering):** Test BOTH $\beta=0.4$ AND **$\beta=0.5$ concentrated single-class Byzantine claims** (`blocked`) across $p_d \in \{0.5, 0.6, 0.8, 0.95\}$ with cap ON/OFF (flat-core dead-sink AND unified AWHS). Report 95% Wilson CIs and an explicit `reproduced / not_reproduced / mitigated` verdict per cell.
- **S3 — New Multi-Modal Attack Tests:** Stale-frame replay attack, cross-modal spoofing (RF vs. visual conflict), and GPS/Sybil position spoofing — measuring anomaly-flag detection recall/false-positive rate and FA impact.
- **S4 — Scalability & Stage Latency Benchmark:** Scale sweep $N \in \{64, 256, 512, 1024\}$ plus exact per-stage latency profiling (ms/frame) showing explicitly which path meets Tier-0 (`<1 ms`), Tier-1 (`~1–5 ms`), and Tier-2 deliberative (`~20 ms`) budgets, and which neural stages require GPU or asynchronous offload.
- **S5 — Backward-Compatibility Gate:** Re-run `python3 -m sim.verify` at the very end and verify 5/5 PASS.

### Automated Test Suite (`tests/unified/test_invariants.py`)
Write runnable `pytest`/`unittest` checks covering:
1. Dead-sink DS fusion associativity & commutativity (`< 1e-12` over 5,000 random triples + edge cases).
2. Dual-quorum safety gate & line-quorum cap upper bounds under synthetic worst-case multi-line saturation.
3. Temporal Transformer strict causality (perturbing frame $t+1$ produces exact `0.0` change at output $t$).
4. AoI monotonicity & asynchronous timestamp alignment correctness.
5. PCA train-only fit invariant (test-set statistics cannot alter fitted projection matrix) & orthogonality (`||W^T W - I|| < 1e-12`).
6. Receiver-steered beam geometry sanity (high delivery when receiver is aligned, drop-off with pointing error).
7. Deterministic seed replay (two runs with identical seed match bit-for-bit).
8. End-to-end closed-loop smoke run + `sim.verify` 5/5 pass.

---

## 5. DELIVERABLE REPORT & PUBLICATION-READY VISUALIZATIONS (PHASE 7)

Generate `UNIFIED_AXIS_WAVE_REPORT.md` via `awhs_unified/eval/build_unified_report.py` reading ONLY `results/unified/*.json` and `*.csv` (and committed baseline JSONs for comparison).

### Required Sections in `UNIFIED_AXIS_WAVE_REPORT.md`
1. **Executive Summary (≤12 lines):** What was built, data provenance (real vs. physics-simulated digital twin), which tests passed/failed, the 5 headline metrics, the 3 biggest negative results/limitations, and an honest readiness verdict for IEEE IoT Journal (deadline 2027-01-31).
2. **System Architecture & Implementation Map:** Cleanly map every block in the target diagram (`Input` → `1. Feature Extraction` → `2. Temporal Embedding` → `3. Similarity & Confidence` → `4. AoI & Trust Arbitration` → `5. Qwen3 QLoRA Manager` → `6. PCA Compression` → `Output` → `AXIS-WAVE Coordination Layer`) to its exact file, config parameters, and compute tier.
3. **Data & Training Provenance:** Exact audit of datasets used, local vs. pretrained models, train/val/test split hashes, QLoRA hyperparameters & training curves, PCA retained variance & train-only fit proof.
4. **Controlled Ablation Results (A0–A10):** Full table + per-component verdict answering: *"Does this block genuinely improve safety, accuracy, freshness, latency, or bandwidth — and at what cost?"*
5. **Adversarial, OOD & Stress Results (S1–S4):** Scatter / single-line / multi-line capture, exact E8 ($\beta=0.5$ concentrated) verdict, stale-replay & cross-modal spoof detection, OOD QLoRA evaluation (E6), partition/dropout resilience, and per-stage latency breakdown.
6. **WHAT WE FOUND WRONG — Negative Results, Bottlenecks & Failure Map (MANDATORY):**
   - Explicitly document every hypothesis or diagram component that failed, degraded safety/latency, added overhead exceeding its benefit, failed calibration, or could not be validated on real UAV video/RF data yet.
   - Include exact minimal repro pointers (`results/unified/*.json`) and concrete engineering/research fix paths.
7. **Verification Ledger & Pre-Submission Gap Matrix:** Clear table separating `SETTLED`, `PARTIAL / SCOPED`, `OPEN BLOCKER`, and `PLANNED / NOT CLAIMED`, explicitly distinguishing what is verified by simulation vs. what still requires real UAV hardware/field datasets.
8. **Reproducibility Appendix:** Exact CLI commands, hardware/version table, seeds, trial counts, and SHA-256 hashes of every JSON artifact.

### Required Figures (`results/unified/figs/` — PNG via matplotlib, or clean SVG fallback if matplotlib is absent)
1. `fig1_unified_architecture.png/.svg` — Clean, legible architecture block diagram matching the verified implementation (fixing the garbled text in the reference sketch).
2. `fig2_ablation_benchmark.png` — Multi-panel comparison across scenarios (accuracy, FA, recovery rounds, world AoI) for A0–A10.
3. `fig3_attack_geometry_and_e8.png` — FA vs. $\beta$ by attack geometry (scatter / single-line / multi-line) + E8 weak-prior sweep ($p_d \in \{0.5, 0.6, 0.8, 0.95\}$ at $\beta=0.4$ and $\beta=0.5$ concentrated) with 95% Wilson CIs.
4. `fig4_pca_pareto.png` — Compression ratio / bytes-per-update vs. twin belief error & FA across retained-variance levels (with quantized PCA comparison).
5. `fig5_stage_latency_breakdown.png` — Stacked per-stage latency (Feature Extraction, Temporal Transformer, Arbitration, QLoRA Manager GPU/CPU, PCA, Comms) against Tier-0/1/2 budgets.
6. `fig6_calibration_and_replay_detection.png` — Confidence calibration reliability diagram (ECE before/after) + replay/cross-modal spoof detection ROC/PR or recall-FPR bars.
7. `fig7_beams_and_federation_gating.png` — Delivery % & energy/frame (omni vs. axis-aligned vs. receiver-steered) + KL/movement-gated push reduction vs. staleness/mismatch.
8. `fig8_qlora_training_and_ood.png` — QLoRA training/val loss curve + ID vs. OOD accuracy/latency comparison against handcrafted manager (if local Qwen weights trained).

---

## 6. EXECUTION ORDER & FINAL OUTPUT

Execute strictly in order, saving checkpoints/results after every phase so no work is lost if interrupted:
1. **Phase 0:** Environment, repo, local-model & dataset audit (`results/unified/audit.json`) + `sim.verify` 5/5.
2. **Phase 1:** Schemas, config, dead-sink DS fusion, line-quorum cap, and core invariant unit tests.
3. **Phase 2:** Multi-modal Input Layer + real loaders + physics-grounded twin generator + Feature Extraction (CNN/ViT + RF + Telemetry) + Causal Temporal Transformer + Calibrated Similarity & Confidence.
4. **Phase 3:** AoI & Trust Arbitration + Train-only PCA Compression + Digital Twin closed-loop execution & monitor.
5. **Phase 4:** AXIS-WAVE Coordination Layer (dynamic axis clustering, movement+KL federation, receiver-steered beams, adaptive wave+RB scheduler, fault injection).
6. **Phase 5:** Qwen3-0.6B QLoRA data export, RTX 4090 GPU fine-tuning, fast-path/deliberative router, and ID + OOD evaluation.
7. **Phase 6:** Run full ablation ladder (A0–A10), stress/E8/replay/scalability battery (S1–S4), full `pytest` suite, and final `sim.verify` 5/5 check.
8. **Phase 7:** Run `build_unified_report.py` to generate all figures and `UNIFIED_AXIS_WAVE_REPORT.md`.

Finish your run with a concise **10–15 line CLI summary**:
- Pass/fail status of unit tests & `sim.verify` (5/5)
- Data provenance used (whether real visual/RF datasets existed on disk or physics-simulated twin)
- Top 5 measured numbers from the unified architecture vs. core baseline
- Top 3 negative results / bottlenecks / failure regimes discovered
- Exact paths to `UNIFIED_AXIS_WAVE_REPORT.md`, `results/unified/`, `results/unified/figs/`, and the QLoRA checkpoint.
