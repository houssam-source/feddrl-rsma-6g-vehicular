# A\* / Q\* vs. FedDRL-RSMA: Latency Optimization Analysis & Methodology Reverse-Engineering

**Scope.** Assessment of whether adding **A\*** (best-first tree search) and **Q\*** (exact/optimal Q-learning) to the FedDRL-RSMA framework would optimize network latency across vehicles. Based on (a) a reverse-engineering of the paper's solution (Sections III–V) as implemented and measured in this repository (330 runs, 5 seeds), and (b) an empirical benchmark of an A\*-style scheduler against the paper's greedy DQN on identical episodes with an identical trained policy.

---

## 1. Verdict (summary)

| Question | Answer |
|---|---|
| Would **A\*** improve *data-plane* latency/freshness? | **Yes — substantially, and measurably.** Best-first search over the Stage-1 scheduling tree (learned Q as heuristic, terminals scored by the true Eq. 44 reward) improves utility by **+35.6%**, cuts mean uRLLC AoI from **1.67 → 1.00 mini-slots (−39.8%)**, and raises SE by **+22.5%** on identical episodes. |
| Would **A\*** be deployable *per mini-slot*? | **No — not on a CPU control plane.** Decision latency rises **1.70 → 29.6 ms/slot (17.4×)**. That is ~237× the 0.125 ms mini-slot budget (unoptimized Python/torch CPU numbers). It becomes viable only as a **hybrid**: frame-granularity scheduling (1 ms), GPU/batched terminal scoring, or a small beam (8–12 terminals) for eMBB-heavy slots. |
| Would **Q\*** (exact Q-learning) help? | **No.** The Stage-1 state is continuous (89-dim) → tabular Q\* is infeasible (`10^89` cells at 10 bins/dim); DQN already approximates Q\* and converges (validation curves plateau); the binding constraint in federation is **client drift**, not Q-estimation bias — which is exactly what Meta-DQN (Stage 3) addresses. |
| Net recommendation | Keep DRL as the per-mini-slot controller. Add A\* as an **inference-time policy-improvement wrapper** where compute allows, and as an **offline certification oracle** for the paper's evaluation. Do not pursue exact Q\*. |

**Why the A\* gain is so large:** the greedy DQN commits to its first argmax path, while the learned Q-function is a usable *ranking* of partial schedules. Scoring ~25 terminal candidates with the true PHY reward and taking the argmax is an inference-time policy-improvement step (AlphaZero-style): it corrects the network's myopia without any retraining. The search also directly minimizes AoI because terminal scoring includes the AoI transition (Eq. 30).

---

## 2. Reverse-engineered methodology (paper Sections III–V, as built and measured)

### 2.1 Problem factorization — why three stages

The joint control vector `Ω(t) = {A(t), {p_c,b}, {p_k,b}, {C_k,b}, {x_k,b}}` couples (i) a **combinatorial** per-mini-slot RB assignment under mask constraints, (ii) **continuous** radio variables (phases, power split, common-rate split), and (iii) **inter-agent federation** with communication budgets. Instead of one joint policy, the paper factorizes:

- **Stage 1 — FedDQN (Eqs. 43–47): sequential masked scheduling.** The schedule `x` is built one `(k,b)` assignment at a time; each action is one assignment or `stop` (Eq. 45); **action masking** removes assignments that violate the user-RB cap `B_k^max`, per-RB service caps, the power reservation, or the RF-chain limit `1+|K_b| ≤ N_RF`; **zero intermediate rewards** — only the terminal `stop` produces `r_DQN` (Eq. 44, system utility minus QoS shortfall and idle-RB penalty). Local TD learning with masked bootstrap (Eqs. 45–46); FedAvg over full Q-networks weighted by valid transition counts (Eq. 47).
- **Stage 2 — FedDDPG (Eqs. 48–55): conditional continuous control.** Conditioned on the Stage-1 schedule, the actor emits raw phases, a total-power scalar, power logits, and common-rate logits (Eq. 49), mapped to feasible variables *by construction* (Eqs. 50–53): `φ = π·tanh(φ̂)` keeps constant modulus; `P_use = P_max·σ(P̂)` bounds radiated power; masked softmaxes allocate stream power and common rate. **No constraint repair, no dual-variable loop — ever.** Only the **actor** is federated; critics remain local.
- **Stage 3 — Meta-DQN (Eqs. 59–61): adaptive aggregation at the BS.** Clients upload random-projection sketches (Eq. 59) at cost `C_r^sk = V_r(d_sk+d_sum)q_sk` (Eq. 60); a BS-side DQN picks the next aggregation interval `τ ∈ {1,2,4,8,16}`; reward = validation-utility improvement minus normalized sketch + UL/DL aggregation costs (Eq. 61).

### 2.2 Decision pipeline and latency budget (measured)

Per mini-slot (`T_m = 0.125 ms` air-interface slot), inference is: ≤ 18 masked DQN forwards (89 → 128 → 128 → 49 MLP), one DDPG actor forward (311 → 128 → 128 → 231), then closed-form RZF beams (Eqs. 13–15), SINRs (18–19), and FBL rates (21–23) — all O(B·K·N·N_RF + K³).

Measured on this machine (unoptimized single-thread torch/NumPy, seed-42 policy): greedy decision **1.70 ms/slot** (p95 2.16, max 3.42). Note this Python figure is a *conservative upper bound* — a deployed BS would use batching/quantized inference; the relevant comparison is the **17.4× relative A\* overhead** (§5).

Federation (measured on the 144-core school server, 100 rounds): **61–64 s per seed** single-threaded; per-round monitoring = K·(64+8)·32 = 18.4 kbit; each full aggregation ≈ 465 KB × K. Meta-DQN moved `τ: 4 → 8 → 16` during training, cutting total federation traffic to **145 MB vs 772 MB** for fixed `τ = 1` (−81.2%) and **−63.9%** vs Centralized DRL (402 MB).

### 2.3 Reward design and why

The reward (Eqs. 44/54) is the min-max-normalized weighted objective `w_SE·R̃ + w_EE·η̃ − w_AoI·Δ̃` minus QoS shortfall (`λ_Q`) and idle-RB penalty (`λ_I`, only when feasible unscheduled traffic remains). Consequences:

- **Terminal-only credit assignment** makes Stage 1 learnable by masked-bootstrapped DQN — and is exactly why A\* degenerates to greedy best-first on `g = 0` paths (§3.1).
- **Feasibility by construction** (Eqs. 50–53) yields zero constraint violations — verified by the 29-check suite (power ≤ P_max, constant modulus, unit-norm beams, common-rate feasibility, mask invariants on every executed slot).
- **Anchors frozen from training calibration only** — utilities comparable across methods without leakage.

### 2.4 Measured performance envelope (330 runs, 5 seeds)

Throughput-oriented, default K = 8: FedDRL-RSMA utility `0.369 ± 0.054`, SE `3.018 ± 0.306` bps/Hz, EE `35.19 ± 2.05` Mbit/J, mean uRLLC AoI `2.01 ± 0.96` mini-slots, QoS violation `5.1 ± 3.8%`; actor-only federation uses `145.3 MB` vs `505.7 MB` for full-model FL (−71.3%). Robustness at K = 12, 140 km/h: utility `0.048`, AoI `3.88` mini-slots. Convergence curves plateau after ~40 rounds (Fig. 1 of the results PDF).

---

## 3. Would A\* optimize latency? — theoretical analysis

### 3.1 What A\* needs vs. what this problem is

A\* needs a discrete graph, an (approximately) admissible heuristic, known edge costs, and known/modelable transitions. Layer by layer:

- **Stage 1 (schedule tree):** structurally eligible — ≤ 18 levels, branching 12–48 after masking. But: (a) **all intermediate rewards are zero** (§2.3), so `g(n) = 0` everywhere and A\* collapses to **greedy best-first on `h`** — A\*'s optimality edge over greedy search has nothing to act on; (b) terminal values are stochastic, revealed only by full PHY evaluation (beams + SINRs + FBL), so this is really *rollout-based search* (MCTS-like), where admissibility guarantees are void; (c) a learned-Q heuristic `h = max_a Q(s,a)` is **not admissible** (function-approximation overestimation), so formally you are already running approximate best-first search.
- **Stage 2 (continuous radio):** not applicable. 128 phase dims + 54 power logits + 48 rate logits; even 4 bins/axis ⇒ `4^230` nodes. This layer *requires* a continuous policy — which is why the paper uses DDPG there.
- **Stage 3 (`τ` selection):** a 5-arm bandit; solved by Meta-DQN. Search adds nothing.

### 3.2 The control-plane latency budget (the real constraint)

uRLLC is scheduled **every 0.125 ms mini-slot**; the decision must land before the slot starts. Measured (§5): greedy = **1.70 ms/slot**, A\* (≤300 nodes, early-stopped at 25 terminals) = **29.6 ms/slot** — 17.4× the greedy cost and ~237× the mini-slot duration on an unoptimized CPU stack. A practical BS shrinks the greedy figure ~10–50× (quantized ONNX/GPU ⇒ ~0.03–0.1 ms, inside budget); A\* shrinks less (terminal scoring is 25 × [DDPG forward + PHY eval], inherently serial) to roughly ~3–8 ms — **still over the per-mini-slot budget**, but viable at **frame granularity (1 ms)** for eMBB-heavy slots or on a GPU co-processor.

### 3.3 Where A\* legitimately fits in this stack

1. **Inference-time policy improvement (validated, §5):** best-first over the DQN's own tree with true-reward terminals — +35.6% utility, −39.8% AoI at 17.4× compute. Deployable where the control plane has slack (frame-level eMBB scheduling, GPU scoring).
2. **Offline certification oracle:** exhaustive terminal scoring certifies the DQN suboptimality gap per operating point — a number no paper in this area reports; one experiment, zero runtime cost.
3. **A different layer entirely:** multi-RSU backhaul routing — a genuine graph problem where A\* is the right tool (out of this paper's single-cell scope).

---

## 4. Would Q\* (exact Q-learning) help?

- **Q\* is the objective; DQN is the approximation.** Measured validation curves plateau — residual suboptimality is dominated by *exploration and federation drift*, not by Q-estimation bias. And §5 shows a cheaper fix for inference-time myopia: search over the learned tree, no retraining.
- **Tabular Q\* is infeasible.** Stage-1 state: 89 continuous dims (16 PCA-CSI + 8 speeds + 8 AoI + 8 QoS + 48 partial-assignment bits + 1 power level). At 10 bins/dim: `10^89` states; the sequential 18-step, 49-action joint space makes exact value iteration doubly impossible.
- **Linear Q\*** converges but cannot represent nonlinear mmWave structure (AoD/path interference — the very thing hybrid beamforming exploits); deep nets exist because LFA underfits here.
- **Federation breaks exactness anyway.** Non-IID mobility/AoI trajectories create client drift — the paper's Stage 3 exists *because* cross-client divergence, not local Q-optimality, bounds utility. Making one client closer to Q\* does not fix heterogeneity.

---

## 5. Empirical test (identical policy, identical episodes)

**Setup.** FedDRL-RSMA trained on the default scenario (seed 42, R = 100, throughput weights) — 64 s. Then 20 held-out episodes × 32 mini-slots = 640 slots, *same episode seeds for both policies*. (Benchmark seeds 91000+ep differ from the paper's test protocol, so absolute levels are slightly below the paper's test set — both policies share identical conditions, so the deltas are like-for-like.)

| Metric | Greedy DQN (paper's inference) | A\* (Q-heuristic, ≤25 terminals) | Δ |
|---|---|---|---|
| Weighted utility | 0.366 | 0.497 | **+35.6%** |
| Sum SE (bps/Hz) | 2.650 | 3.247 | **+22.5%** |
| Energy efficiency (Mbit/J) | 33.16 | 40.62 | **+22.5%** |
| Mean uRLLC AoI (mini-slots) | 1.667 | 1.002 | **−39.8%** |
| QoS violation (%) | 0.141 | 0.129 | −8.6% (rel.) |
| Decision latency mean (ms/slot) | 1.70 | 29.58 | **×17.4** |
| Decision latency p95 (ms/slot) | 2.16 | 42.45 | — |
| Decision latency max (ms/slot) | 3.42 | 63.93 | — |
| Nodes expanded / terminals scored | ≤18 forwards | 25 (early stop hit every slot) | — |

**Reading.** Search converts the learned Q-function from a *controller* into a *ranker*, then lets the PHY score the candidates — every metric improves, freshness nearly halves. The cost is real: 25 serial terminal evaluations (each = DDPG forward + beamforming + SINRs + FBL) dominate the 29.6 ms. Pruning terminals to 8–12 or batch-scoring terminals on GPU moves the knee toward feasibility; QoS violation barely moves because it is already near zero on these episodes.

---

## 6. Recommendation

1. **Do not replace the DRL core with A\*/Q\*.** Exact A\* has no edge here (zero intermediate rewards → degenerate; inadmissible learned heuristics → approximate anyway; Stage 2 not searchable). Exact Q\* is intractable and orthogonal to the federation bottleneck.
2. **Do add A\* as an inference-time wrapper where compute allows** — it is the single biggest measured quality jump available without retraining (+35.6% utility, −39.8% AoI). Practical recipe: greedy DQN every mini-slot; A\* beam (8–12 terminals) at 1 ms frame boundaries or on a GPU co-processor for eMBB-heavy slots; ship the DQN as the guaranteed-latency fallback.
3. **Use A\* as the evaluation oracle** in the paper: report the DQN-vs-search utility gap at each operating point — it quantifies headroom and strengthens the experimental section.
4. **If end-to-end latency is the true target**, the bigger levers are (a) FBL `ε`/blocklength tuning, (b) two-timescale scheduling (uRLLC per mini-slot, eMBB per frame), (c) quantized/pruned inference for sub-0.1 ms decisions, and (d) A\*-based RSU backhaul routing if the scenario goes multi-cell.

## 7. Shared-belief simulation — does a belief system help?

**Setup.** uRLLC success feedback reaches the controller with a delay of `d` mini-slots (HARQ-style ACK delay). A *shared belief system* = a BS-broadcast belief: per-vehicle success-probability EMA `p` from the delayed ACK stream, plus the last-known AoI aged by the delay; the belief corrects both the controller state and the A\* terminal scoring (`E[Δ⁺] = p·1 + (1−p)·(Δ̂+1)`). One seed-42 policy per configuration, 12 held-out episodes × 32 mini-slots (384 slots/row, identical seeds).

| Row | Controller | Delay | Utility | Mean uRLLC AoI | ms/slot |
|---|---|---|---|---|---|
| A | Greedy DQN (paper) | 0 | 0.413 | 2.42 | 1.87 |
| B | A\* (true-reward terminals) | 0 | 0.511 | 1.70 | 26.2 |
| C | A\* + belief scoring | 0 | 0.498 | 1.98 | 26.7 |
| D | Greedy DQN | 2 slots | 0.408 | 2.28 | 1.90 |
| E | A\* | 2 slots | 0.511 | 1.65 | 26.0 |
| F | A\* + belief scoring | 2 slots | 0.503 | 1.91 | 25.7 |
| G | Belief-DQN greedy (retrained, 4-dim belief state) | 2 slots | 0.430 | 3.14 | 1.97 |

**Findings.**

1. **A\* is robust to delayed AoI feedback.** Row E retains ~100% of the A\* gain over greedy (utility 0.511 vs 0.413; AoI 1.65 vs 2.28) even when its *state* is 2 slots stale, because terminal scoring re-evaluates every candidate against the **current** channel through the PHY. The search effectively self-corrects stale beliefs by measurement — a structurally stronger response to feedback delay than belief propagation.
2. **Hand-crafted belief-expected scoring is slightly counter-productive** (C < B, F < E, by ~1.5–2.5% utility and ~15% AoI). With the current-channel PHY available at scoring time, the *realized* success outcome discriminates terminals more sharply than an EMA-smoothed expectation; the belief prior dulls urgency differences. Belief scoring costs <1 ms extra (≈free) but buys nothing here.
3. **A learned belief (belief-augmented DQN) recovers +5.3% utility over stale-state greedy (G vs D) but degrades AoI** (3.14 vs 2.28) — and it suffered a train/eval shift: during training its belief vector was computed from realized feedback, while at evaluation the AoI block was stale. Training the belief-DQN with a *matched delayed-feedback pipeline* is the correct follow-up; as simulated, hand-crafted belief scoring + A\* is the more reliable combination.
4. **Latency:** belief scoring adds <1 ms to A\* (25.7–26.7 vs 26.0–26.2 ms) — negligible; the belief vector is a tiny broadcast (4 scalars/vehicle), consistent with the paper's sketch-monitoring budget.

**Bottom line.** Add the A\* scheduler (it is insensitive to the delay that motivates belief systems); treat the shared belief as an optional 4-dim state augmentation whose value is *policy-dependent* — helpful for utility when learned (+5.3%), not helpful as a handcrafted scoring prior. The full simulation matrix is reproducible via `experiments/sim_shared_belief_astar.py`.

---

*Artifacts.* Benchmark harness: `experiments/benchmark_astar.py`; shared-belief simulation: `experiments/sim_shared_belief_astar.py`; A\* scheduler: `agents/astar.py`; shared belief: `agents/belief.py` (config: `agents.astar`, `agents.shared_belief`); raw numbers: `results/benchmarks/astar_qstar.json`, `results/benchmarks/shared_belief_astar.json`; this report: `REPORT_Astar_Qstar.md`.

---

## 8. Five-seed Monte Carlo of the A* grid (correction to the single-seed picture)

The §5 benchmark used one seed and throughput weights only. Running the full Monte Carlo (`experiments/run_astar_grid.py`: per (operating point × seed) train once, evaluate greedy / A\* / A\*+belief / A\*-d2 under the paper's test protocol; 20 jobs on the school server) produced a **two-sided result**:

| Controller (default scenario) | Utility (T) | Utility (E) | Utility (F) | AoI (T) | AoI (F) |
|---|---|---|---|---|---|
| FedDRL-RSMA (paper greedy) | 0.337 ± 0.130 | 0.396 ± 0.047 | **0.200 ± 0.038** | 3.21 | **1.45** |
| FedDRL-RSMA + A\* | **0.465 ± 0.171** | **0.570 ± 0.085** | 0.096 ± 0.108 | **1.83** | 2.35 |
| FedDRL-RSMA + A\* + belief | 0.428 ± 0.166 | 0.562 ± 0.086 | 0.033 ± 0.147 | 2.63 | 3.23 |
| FedDRL-RSMA + A\* (d = 2) | **0.465 ± 0.169** | **0.571 ± 0.086** | 0.112 ± 0.092 | **1.81** | 2.19 |

(5 seeds, mean ± 95% CI; T/E/F = throughput/energy/freshness weights; decision latency 2.3 → 41 ms/slot.)

**A\* with immediate-reward terminals wins under throughput (+38%) and energy (+44%) weights but inverts under freshness weights (−52% utility, AoI 1.45 → 2.35).** Cause: terminal scoring maximizes the *one-step* Eq. (44) reward, while the trained FedDQN optimizes the discounted *return* (γ = 0.95) and thereby keeps the AoI field sustainable across mini-slots; one-step maximization over-schedules current-slot successes at the expense of future urgent slots. The same amplification appears at K = 12, 140 km/h (A\* utility −0.299 vs. paper +0.013). The delayed-feedback (d = 2) variant tracks the instantaneous variant within CI in all regimes, confirming §7's robustness finding.

**Revised verdict.** Deploy A\* for throughput/energy slices and as an offline oracle; **do not deploy it under freshness weights until terminal scoring is value-aware** (score = r + γ·max_a′ Q(s′, a′)) or uses short H-step rollouts — the concrete next implementation step. The full comparison is typeset in `results/FedDRL_RSMA_AStar_Report.pdf` (same WSDM design as the main results PDF), with raw data in `results/raw/*astar*` and Tables 6–7 in `results/tables/`.
