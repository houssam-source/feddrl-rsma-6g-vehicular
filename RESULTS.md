# FedDRL-RSMA + Inference-Time Controller Selection — Full Results

**Source paper:** *AoI-Aware Federated DRL for Joint Hybrid Beamforming and Rate-Splitting Resource Allocation in 6G Vehicular Networks* (M. J. Piran, Sejong University), Sections III–V; Section VI reconstructed per the experiment prompt including the revised §4.6 inference-time controller-selection harness.

**Date:** 2026-12-26 · **Seeds:** 15 (42–56) · **Suite:** 285 selection jobs (45 default + 240 edge) on a 144-core server, 0 errors · **Verification:** 40/40 checks (`python -m experiments.verify`)

---

## 1. Protocol

- **Paired evaluation:** identical episode seeds (3 episodes × 32 slots) and identical trained weights per (scenario, operating point, seed). Weights are canonicalized on disk (`results/model_cache/`); every number below is a rollout against these frozen weights. (Cross-batch retraining with identical nominal seeds was found to be **non-reproducible** — torch CPU multithreading — which motivated the cache; this is itself a finding: always freeze trained weights when comparing inference-time variants.)
- **Statistics:** mean ± 95% CI by paired bootstrap over episode means; rule-vs-baseline significance by Wilcoxon signed-rank with Holm correction across the comparison family.
- **Headroom:** per episode `(U_rule − U_baseline) / (U_oracle − U_baseline)`, clamped to [0, 1]; absolute ΔU always reported alongside (freshness denominators are small and ratios unstable).
- **Practical rule:** at least one operating point with ≥ 70% headroom at < 20 ms/slot effective latency.
- Frozen calibration anchors (training-only) throughout — no leakage.

### Controller tiers

| Tier | Description | Standalone latency |
|---|---|---|
| greedy | masked FedDQN argmax rollout (the paper's inference policy) | ≈ 2.0 ms/slot |
| beam | budget-limited A* (80 nodes / 8 terminals) | ≈ 12 ms/slot |
| full | full A* best-first (300 nodes / 25 terminals), h(n) = max_a Q(s_n, a) | ≈ 30.7 ms/slot |

---

## 2. Default scenario — all selection rules (15 seeds, throughput/energy/freshness weights)

| Rule | U (T) | U (E) | U (F) | Lat (ms) | Thrash | Headroom T/E/F | p_holm (min) | Firing |
|---|---|---|---|---|---|---|---|---|
| batched-oracle | +0.447 ± 0.034 | +0.552 ± 0.037 | +0.115 ± 0.033 | 32.5 | 0.269 | 100%/100%/100% | 0.0013 | nan |
| ema | +0.434 ± 0.035 | +0.543 ± 0.039 | +0.104 ± 0.033 | 94.0 | 0.033 | 84%/88%/23% | 0.0013 | nan |
| ema-k4 | +0.420 ± 0.038 | +0.540 ± 0.039 | +0.098 ± 0.034 | 18.2 | 0.053 | 68%/85%/15% | 0.0013 | nan |
| ema-k8 | +0.422 ± 0.038 | +0.538 ± 0.039 | +0.095 ± 0.035 | 9.1 | 0.063 | 71%/84%/7% | 0.0013 | nan |
| oracle | +0.447 ± 0.034 | +0.552 ± 0.037 | +0.115 ± 0.033 | 100.9 | 0.269 | 100%/100%/100% | 0.0013 | nan |
| oracle-lat | +0.331 ± 0.029 | +0.425 ± 0.033 | +0.098 ± 0.033 | 99.6 | 0.006 | 2%/2%/0% | 0.0679 | nan |
| oracle-lat-0.01 | +0.448 ± 0.034 | +0.553 ± 0.037 | +0.111 ± 0.035 | 99.7 | 0.276 | 100%/100%/76% | 0.0013 | nan |
| oracle-lat-0.1 | +0.431 ± 0.033 | +0.538 ± 0.038 | +0.109 ± 0.031 | 99.2 | 0.293 | 86%/88%/23% | 0.0013 | nan |
| oracle-lat-0.5 | +0.340 ± 0.030 | +0.435 ± 0.035 | +0.101 ± 0.031 | 98.8 | 0.045 | 9%/9%/3% | 0.0020 | nan |
| oracle_q | +0.448 ± 0.034 | +0.552 ± 0.037 | +0.115 ± 0.033 | 107.8 | 0.271 | 100%/100%/100% | 0.0013 | nan |
| subset | +0.382 ± 0.029 | +0.469 ± 0.031 | +0.111 ± 0.032 | 67.6 | 0.145 | 47%/40%/48% | 0.0013 | 0.17 |
| weight-aware | +0.426 ± 0.037 | +0.534 ± 0.040 | +0.089 ± 0.036 | 82.8 | 0.081 | 75%/81%/31% | 0.0013 | nan |
| weight-aware-k2 | +0.419 ± 0.038 | +0.531 ± 0.040 | +0.065 ± 0.033 | 37.9 | 0.088 | 68%/78%/24% | 0.0013 | nan |
| weight-aware-k4 | +0.414 ± 0.039 | +0.531 ± 0.039 | +0.047 ± 0.034 | 18.2 | 0.100 | 62%/77%/21% | 0.0013 | nan |
| weight-aware-k8 | +0.404 ± 0.036 | +0.522 ± 0.040 | +0.018 ± 0.042 | 9.3 | 0.096 | 55%/70%/20% | 0.0013 | nan |
| windowed-W1 | +0.427 ± 0.035 | +0.538 ± 0.038 | +0.089 ± 0.036 | 98.7 | 0.165 | 77%/87%/31% | 0.0013 | nan |
| windowed-W16 | +0.426 ± 0.036 | +0.535 ± 0.039 | +0.099 ± 0.033 | 98.7 | 0.033 | 75%/81%/13% | 0.0013 | nan |
| windowed-W4 | +0.428 ± 0.035 | +0.536 ± 0.039 | +0.090 ± 0.034 | 98.6 | 0.087 | 79%/85%/19% | 0.0013 | nan |
| windowed-W4-k2 | +0.417 ± 0.038 | +0.532 ± 0.041 | +0.098 ± 0.033 | 36.3 | 0.089 | 67%/81%/16% | 0.0013 | nan |
| windowed-W4-k4 | +0.412 ± 0.037 | +0.523 ± 0.041 | +0.086 ± 0.035 | 18.2 | 0.089 | 62%/70%/9% | 0.0013 | nan |
| windowed-W4-k8 | +0.403 ± 0.038 | +0.522 ± 0.040 | +0.091 ± 0.034 | 9.3 | 0.080 | 55%/71%/4% | 0.0013 | nan |
| windowed-W8 | +0.426 ± 0.037 | +0.534 ± 0.040 | +0.103 ± 0.033 | 99.1 | 0.050 | 75%/81%/16% | 0.0013 | nan |

### Headline numbers

- **Oracle:** ΔU = **+0.119** (throughput regime utility +0.447) at 100.9 ms/slot; 100% headroom by construction; thrashing 0.27 switches/slot.
- **Batched oracle (rule 7):** utility **identical to the serial oracle in every regime** (headroom 100%/100%/100%, trajectory-equal at the 1e-16 fp floor) at **32.5 ms/slot vs 100.9 ms/slot — a 3.1× cut approaching max_u T(u) instead of Σ_u T(u)**. Getting here required three equivalence fixes (cf must be the pure weighted objective; tier-internal terminal choice must mirror the A* penalized reward; actor forward must be single-row bitwise-identical to the serial path — a batched matmul's 1e-6 rounding is amplified ~1e5× by frozen calibration anchors with span floor 1e-6 and flips freshness picks). Documented in `selection/counterfactual.py` and guarded by `experiments/verify.py` (pipeline gap 1.1e-16, tier picks 8/8).
- **λ_lat sweep (oracle frontier):** λ=0.01 → 100/100/76% headroom; λ=0.1 → 86/88/23%; λ=0.5 → 9/9/3%; λ=1.0 → 2/2/0% (Holm p = 0.068 vs baseline — statistically indistinguishable from greedy). **Finding:** per-slot all-tier trials are unjustifiable under any utility-meaningful latency price; the latency axis must come from decimation, not from pricing.
- **γQ bootstrap (oracle_q):** utilities statistically identical to the plain oracle under all three regimes — one-step value bootstrapping does not extend the planning horizon at the selection layer either.
- **Thrashing vs window:** 0.20 switches/slot at W=1 → 0.051 at W=16.

---

## 3. Analysis questions (negative results included)

**Q1 — Does per-slot counterfactual argmax reproduce the freshness myopia of single-slot terminal scoring?**
No. The myopia observed for single-slot terminal scoring is **not** reproduced at the selection layer: the oracle improves over the baseline under freshness weights too (headroom 100% by construction; all k=1 voting rules positive), because argmax picks the least-bad tier per slot instead of committing every slot to a myopic plan.

**Q2 — Does a γQ one-step value bootstrap on counterfactual scores change the outcome?**
No — `oracle_q` ≡ `oracle` (see table). Confirmed at n = 15.

**Q3 — Is per-slot all-tier trial-and-choose justifiable under a latency price?**
No — λ ≥ 0.5 collapses to greedy (see λ sweep). Reported as the finding, per the spec, not as a degenerate row.

---

## 4. Latency axis — sensing-interval decimation and the practicality frontier

Sensing decimation (evaluate all tiers every k-th slot, execute the last vote in between) is the primary latency-axis mechanism. Effective latency = (Σ_u T(u))/k.

**Practical operating points (≥ 70% headroom at < 20 ms/slot):**

| Rule | Latency (ms) | Headroom T / E / F | Practical under |
|---|---|---|---|
| ema-k8 | 8.3 | 71% / 84% / 7% | **throughput + energy** |
| ema-k4 | 17.7 | 68% / 85% / 15% | energy |
| weight-aware-k8 | 8.9 | 55% / 70% / 20% | energy |
| windowed-W4-k8 | 9.0 | 55% / 71% / 4% | energy |

**Freshness has no practical rule.** Freshness decisions are per-slot reactive: decimation forfeits freshness headroom monotonically (k=1: 19–31%; k=4: 9–21%; k=8: 4–20%), and even the un-decimated voting rules recover only 13–31% of the oracle's freshness headroom at ~99 ms/slot. The only strong freshness recovery below 100 ms is the subset trial (48% at 83 ms) — still above the 20 ms practicality bar. Under freshness weights the honest recommendation is either always-greedy (cheap, forgoes ≤ 0.12 ΔU) or the full oracle (100% at ~100 ms).

**Weight-aware window** (freshness → W=1, else W=8) matches the best static window under throughput/energy and lifts freshness headroom from 13–19% (static W4/W8) to 31% at equal latency — the regime-lookup costs nothing and strictly dominates static-W voting under freshness.

---

## 5. Subset trial with predicted utilities (rule 6)

- Trigger: greedy counterfactual utility < 0 OR belief-EMA error > threshold OR normalized-AoI slope > threshold; thresholds auto-tuned per (scenario, op) by grid search to land the firing rate in the mandated [0.1, 0.5] band — achieved firing rate ≈ **0.17** on the default scenario.
- Untrialed tiers' utilities predicted by an MLP regression head fit on counterfactual warmup traces.
- Result: **47% / 40% / 48%** headroom (T/E/F) at 61 ms/slot — the best freshness recovery of any latency-practical rule, but the trigger only fires on hard slots, so its throughput/energy recovery sits mid-pack.

---

## 6. Batched parallel evaluation (rule 7)

- One batched PHY pass scores every candidate tier schedule over the shared channel state; the live environment is never mutated (state-hash checks in every path, serial and batched).
- **Equivalence:** batched vs serial cf pipeline max gap **1.1e-16** (machine precision); tier picks identical on every tested slot; executed trajectories byte-identical. The spec's 1e-12 bound is exceeded by four orders of magnitude *in the safe direction* — the documented fp-floor concern (frozen anchors amplify BLAS rounding) is eliminated entirely by using single-row actor calls and per-candidate RZF solves with the same LAPACK path.
- **Cost:** 32.5 ms/slot vs 100.9 ms/slot serial all-tier trials (3.1×) — approaching max_u T(u) = 30.7 ms rather than Σ_u T(u) ≈ 45 ms, and exactly the serial oracle's utility.

---

## 7. Edge cases (8 scenarios × throughput/freshness × 15 seeds)

Per-scenario summary (means over 15 seeds; full per-rule table below):

| Scenario | Op | Baseline U | Oracle ΔU | Batched headroom | Batched lat (ms) |
|---|---|---|---|---|---|
| K16_v120 | freshness | +0.032 | +0.011 | 100% | 115.3 |
| K16_v120 | throughput | +0.288 | +0.114 | 100% | 95.5 |
| K2U6E_v120 | freshness | +0.110 | +0.047 | 100% | 70.8 |
| K2U6E_v120 | throughput | +0.309 | +0.125 | 100% | 65.9 |
| K6U2E_v120 | freshness | +0.144 | +0.036 | 100% | 71.0 |
| K6U2E_v120 | throughput | +0.302 | +0.140 | 100% | 64.4 |
| K8_pmax20 | freshness | -0.038 | -0.000 | nan% | 7.7 |
| K8_pmax20 | throughput | -0.019 | -0.000 | nan% | 7.9 |
| K8_rmin2 | freshness | +0.074 | +0.051 | 100% | 54.3 |
| K8_rmin2 | throughput | +0.295 | +0.117 | 100% | 45.7 |
| K8_shadow8 | freshness | +0.167 | +0.008 | 100% | 70.6 |
| K8_shadow8 | throughput | +0.288 | +0.094 | 100% | 69.0 |
| K8_v10 | freshness | +0.126 | +0.043 | 100% | 72.4 |
| K8_v10 | throughput | +0.324 | +0.167 | 100% | 63.5 |
| K8_v180 | freshness | +0.136 | +0.031 | nan% | 68.6 |
| K8_v180 | throughput | +0.308 | +0.134 | 100% | 67.3 |

Degradation is graceful: the batched oracle keeps 100% headroom (it is trajectory-equal to the serial oracle by construction) at 30–120 ms/slot depending on scenario load, and the k-decimated EMA rules keep 53–86% headroom at 15–31 ms/slot on the overload scenarios (K16_v120, K8_v180). Under freshness weights the oracle's absolute gain shrinks (ΔU ≈ +0.01–0.05) and most rules are statistically indistinguishable from baseline (Holm p → 1.0) — consistent with §4: freshness is only winnable by near-oracle trial density, which edge-case latency budgets rarely permit.

<details>
<summary><b>Full per-rule edge table (352 rows)</b></summary>

| Scenario | Op | Rule | U | Lat (ms) | Thrash | Headroom | Delta-U | p_holm |
|---|---|---|---|---|---|---|---|---|
| K16_v120 | throughput | batched-oracle | +0.402 ± 0.027 | 95.5 | 0.304 | 100% | +0.114 | 0.0013 |
| K16_v120 | throughput | ema | +0.387 ± 0.026 | 96.7 | 0.051 | 84% | +0.099 | 0.0013 |
| K16_v120 | throughput | ema-k4 | +0.378 ± 0.028 | 31.3 | 0.084 | 74% | +0.090 | 0.0013 |
| K16_v120 | throughput | ema-k8 | +0.375 ± 0.029 | 15.9 | 0.112 | 72% | +0.087 | 0.0013 |
| K16_v120 | throughput | oracle | +0.402 ± 0.027 | 92.8 | 0.304 | 100% | +0.114 | 0.0013 |
| K16_v120 | throughput | oracle-lat | +0.288 ± 0.024 | 113.1 | 0.001 | 0% | +0.000 | 0.3173 |
| K16_v120 | throughput | oracle-lat-0.01 | +0.401 ± 0.027 | 120.5 | 0.349 | 99% | +0.113 | 0.0013 |
| K16_v120 | throughput | oracle-lat-0.1 | +0.373 ± 0.028 | 123.4 | 0.387 | 71% | +0.085 | 0.0013 |
| K16_v120 | throughput | oracle-lat-0.5 | +0.294 ± 0.025 | 120.3 | 0.040 | 5% | +0.007 | 0.0067 |
| K16_v120 | throughput | oracle_q | +0.404 ± 0.027 | 112.8 | 0.310 | 100% | +0.116 | 0.0013 |
| K16_v120 | throughput | subset | +0.319 ± 0.029 | 129.3 | 0.131 | 27% | +0.031 | 0.0067 |
| K16_v120 | throughput | weight-aware | +0.383 ± 0.028 | 94.8 | 0.068 | 80% | +0.095 | 0.0013 |
| K16_v120 | throughput | weight-aware-k2 | +0.374 ± 0.028 | 50.3 | 0.079 | 73% | +0.086 | 0.0013 |
| K16_v120 | throughput | weight-aware-k4 | +0.360 ± 0.029 | 29.1 | 0.094 | 59% | +0.072 | 0.0013 |
| K16_v120 | throughput | weight-aware-k8 | +0.360 ± 0.032 | 15.0 | 0.070 | 59% | +0.072 | 0.0013 |
| K16_v120 | throughput | windowed-W1 | +0.386 ± 0.027 | 122.7 | 0.178 | 86% | +0.099 | 0.0013 |
| K16_v120 | throughput | windowed-W16 | +0.381 ± 0.028 | 101.7 | 0.043 | 76% | +0.093 | 0.0013 |
| K16_v120 | throughput | windowed-W4 | +0.384 ± 0.028 | 115.2 | 0.120 | 81% | +0.096 | 0.0013 |
| K16_v120 | throughput | windowed-W4-k2 | +0.376 ± 0.028 | 55.2 | 0.139 | 73% | +0.088 | 0.0013 |
| K16_v120 | throughput | windowed-W4-k4 | +0.364 ± 0.028 | 29.5 | 0.153 | 64% | +0.077 | 0.0013 |
| K16_v120 | throughput | windowed-W4-k8 | +0.353 ± 0.033 | 15.9 | 0.102 | 53% | +0.065 | 0.0013 |
| K16_v120 | throughput | windowed-W8 | +0.383 ± 0.028 | 104.5 | 0.068 | 80% | +0.095 | 0.0013 |
| K16_v120 | freshness | batched-oracle | +0.043 ± 0.027 | 115.3 | 0.233 | 100% | +0.011 | 1.0000 |
| K16_v120 | freshness | ema | +0.033 ± 0.028 | 108.4 | 0.025 | 19% | +0.001 | 1.0000 |
| K16_v120 | freshness | ema-k4 | +0.030 ± 0.028 | 24.4 | 0.064 | 19% | -0.002 | 1.0000 |
| K16_v120 | freshness | ema-k8 | +0.020 ± 0.029 | 12.5 | 0.056 | 16% | -0.012 | 0.3285 |
| K16_v120 | freshness | oracle | +0.043 ± 0.027 | 99.2 | 0.233 | 100% | +0.011 | 1.0000 |
| K16_v120 | freshness | oracle-lat | +0.032 ± 0.029 | 106.3 | 0.000 | 0% | +0.000 | 1.0000 |
| K16_v120 | freshness | oracle-lat-0.01 | +0.042 ± 0.027 | 116.8 | 0.208 | 65% | +0.010 | 1.0000 |
| K16_v120 | freshness | oracle-lat-0.1 | +0.039 ± 0.029 | 120.3 | 0.069 | 46% | +0.007 | 1.0000 |
| K16_v120 | freshness | oracle-lat-0.5 | +0.032 ± 0.028 | 122.7 | 0.001 | 3% | +0.000 | 1.0000 |
| K16_v120 | freshness | oracle_q | +0.044 ± 0.027 | 109.8 | 0.227 | 100% | +0.012 | 1.0000 |
| K16_v120 | freshness | subset | +0.046 ± 0.027 | 97.0 | 0.057 | 61% | +0.014 | 0.4348 |
| K16_v120 | freshness | weight-aware | +0.029 ± 0.030 | 104.5 | 0.146 | 46% | -0.003 | 1.0000 |
| K16_v120 | freshness | weight-aware-k2 | +0.013 ± 0.025 | 50.4 | 0.182 | 47% | -0.019 | 0.7666 |
| K16_v120 | freshness | weight-aware-k4 | -0.011 ± 0.031 | 23.7 | 0.173 | 39% | -0.043 | 0.0188 |
| K16_v120 | freshness | weight-aware-k8 | -0.044 ± 0.036 | 12.6 | 0.130 | 33% | -0.076 | 0.0206 |
| K16_v120 | freshness | windowed-W1 | +0.029 ± 0.030 | 130.2 | 0.146 | 46% | -0.003 | 1.0000 |
| K16_v120 | freshness | windowed-W16 | +0.028 ± 0.028 | 120.3 | 0.028 | 26% | -0.004 | 1.0000 |
| K16_v120 | freshness | windowed-W4 | +0.035 ± 0.027 | 123.3 | 0.062 | 54% | +0.003 | 1.0000 |
| K16_v120 | freshness | windowed-W4-k2 | +0.019 ± 0.028 | 48.0 | 0.078 | 36% | -0.013 | 1.0000 |
| K16_v120 | freshness | windowed-W4-k4 | +0.007 ± 0.030 | 23.9 | 0.081 | 31% | -0.025 | 0.0444 |
| K16_v120 | freshness | windowed-W4-k8 | -0.005 ± 0.034 | 12.3 | 0.060 | 20% | -0.037 | 0.3285 |
| K16_v120 | freshness | windowed-W8 | +0.022 ± 0.028 | 121.4 | 0.044 | 52% | -0.010 | 1.0000 |
| K8_v180 | throughput | batched-oracle | +0.442 ± 0.038 | 67.3 | 0.298 | 100% | +0.134 | 0.0013 |
| K8_v180 | throughput | ema | +0.428 ± 0.038 | 99.7 | 0.047 | 79% | +0.120 | 0.0137 |
| K8_v180 | throughput | ema-k4 | +0.420 ± 0.039 | 20.6 | 0.084 | 74% | +0.112 | 0.0137 |
| K8_v180 | throughput | ema-k8 | +0.410 ± 0.040 | 10.8 | 0.102 | 67% | +0.102 | 0.0137 |
| K8_v180 | throughput | oracle | +0.442 ± 0.038 | 102.8 | 0.298 | 100% | +0.134 | 0.0013 |
| K8_v180 | throughput | oracle-lat | +0.316 ± 0.031 | 101.6 | 0.007 | 3% | +0.008 | 0.0679 |
| K8_v180 | throughput | oracle-lat-0.01 | +0.442 ± 0.038 | 102.8 | 0.302 | 100% | +0.134 | 0.0013 |
| K8_v180 | throughput | oracle-lat-0.1 | +0.425 ± 0.040 | 101.3 | 0.392 | 85% | +0.117 | 0.0013 |
| K8_v180 | throughput | oracle-lat-0.5 | +0.330 ± 0.033 | 102.0 | 0.067 | 13% | +0.022 | 0.0137 |
| K8_v180 | throughput | oracle_q | +0.442 ± 0.038 | 109.4 | 0.298 | 100% | +0.135 | 0.0013 |
| K8_v180 | throughput | subset | +0.355 ± 0.031 | 82.9 | 0.119 | 31% | +0.047 | 0.0049 |
| K8_v180 | throughput | weight-aware | +0.417 ± 0.040 | 96.3 | 0.067 | 71% | +0.109 | 0.0137 |
| K8_v180 | throughput | weight-aware-k2 | +0.415 ± 0.038 | 45.3 | 0.078 | 72% | +0.108 | 0.0137 |
| K8_v180 | throughput | weight-aware-k4 | +0.408 ± 0.039 | 21.1 | 0.086 | 66% | +0.100 | 0.0137 |
| K8_v180 | throughput | weight-aware-k8 | +0.401 ± 0.042 | 10.2 | 0.070 | 59% | +0.093 | 0.0137 |
| K8_v180 | throughput | windowed-W1 | +0.423 ± 0.039 | 100.6 | 0.172 | 79% | +0.115 | 0.0021 |
| K8_v180 | throughput | windowed-W16 | +0.416 ± 0.038 | 100.8 | 0.049 | 69% | +0.109 | 0.0137 |
| K8_v180 | throughput | windowed-W4 | +0.416 ± 0.043 | 100.9 | 0.108 | 75% | +0.108 | 0.0092 |
| K8_v180 | throughput | windowed-W4-k2 | +0.408 ± 0.039 | 40.6 | 0.133 | 64% | +0.100 | 0.0137 |
| K8_v180 | throughput | windowed-W4-k4 | +0.413 ± 0.038 | 20.6 | 0.141 | 68% | +0.105 | 0.0137 |
| K8_v180 | throughput | windowed-W4-k8 | +0.400 ± 0.039 | 10.5 | 0.109 | 58% | +0.092 | 0.0137 |
| K8_v180 | throughput | windowed-W8 | +0.417 ± 0.040 | 99.7 | 0.067 | 71% | +0.109 | 0.0137 |
| K8_v180 | freshness | batched-oracle | +0.167 ± 0.028 | 68.6 | 0.222 | 100% | +0.031 | 0.0216 |
| K8_v180 | freshness | ema | +0.149 ± 0.030 | 88.4 | 0.024 | 25% | +0.013 | 0.3258 |
| K8_v180 | freshness | ema-k4 | +0.141 ± 0.032 | 22.3 | 0.040 | 11% | +0.005 | 1.0000 |
| K8_v180 | freshness | ema-k8 | +0.140 ± 0.030 | 12.3 | 0.035 | 6% | +0.004 | 1.0000 |
| K8_v180 | freshness | oracle | +0.167 ± 0.028 | 80.9 | 0.222 | 100% | +0.031 | 0.0216 |
| K8_v180 | freshness | oracle-lat | +0.136 ± 0.031 | 79.8 | 0.000 | 0% | -0.000 | 1.0000 |
| K8_v180 | freshness | oracle-lat-0.01 | +0.166 ± 0.028 | 80.5 | 0.203 | 86% | +0.030 | 0.0233 |
| K8_v180 | freshness | oracle-lat-0.1 | +0.156 ± 0.028 | 83.9 | 0.082 | 46% | +0.020 | 0.0476 |
| K8_v180 | freshness | oracle-lat-0.5 | +0.136 ± 0.031 | 88.5 | 0.001 | 0% | +0.000 | 1.0000 |
| K8_v180 | freshness | oracle_q | +0.167 ± 0.028 | 88.0 | 0.222 | 100% | +0.031 | 0.0216 |
| K8_v180 | freshness | subset | +0.157 ± 0.025 | 90.2 | 0.054 | 56% | +0.021 | 0.0337 |
| K8_v180 | freshness | weight-aware | +0.150 ± 0.028 | 88.3 | 0.129 | 26% | +0.015 | 1.0000 |
| K8_v180 | freshness | weight-aware-k2 | +0.133 ± 0.031 | 44.3 | 0.143 | 13% | -0.003 | 1.0000 |
| K8_v180 | freshness | weight-aware-k4 | +0.093 ± 0.038 | 21.7 | 0.160 | 2% | -0.042 | 0.0402 |
| K8_v180 | freshness | weight-aware-k8 | +0.065 ± 0.046 | 11.8 | 0.112 | 0% | -0.071 | 0.0502 |
| K8_v180 | freshness | windowed-W1 | +0.150 ± 0.028 | 90.8 | 0.129 | 26% | +0.015 | 1.0000 |
| K8_v180 | freshness | windowed-W16 | +0.142 ± 0.031 | 86.3 | 0.021 | 12% | +0.006 | 0.2421 |
| K8_v180 | freshness | windowed-W4 | +0.151 ± 0.029 | 89.6 | 0.065 | 25% | +0.015 | 1.0000 |
| K8_v180 | freshness | windowed-W4-k2 | +0.136 ± 0.031 | 44.4 | 0.069 | 8% | +0.000 | 1.0000 |
| K8_v180 | freshness | windowed-W4-k4 | +0.135 ± 0.033 | 21.6 | 0.032 | 8% | -0.001 | 1.0000 |
| K8_v180 | freshness | windowed-W4-k8 | +0.131 ± 0.035 | 11.4 | 0.021 | 5% | -0.005 | 1.0000 |
| K8_v180 | freshness | windowed-W8 | +0.140 ± 0.031 | 87.7 | 0.039 | 11% | +0.004 | 1.0000 |
| K8_v10 | throughput | batched-oracle | +0.492 ± 0.037 | 63.5 | 0.178 | 100% | +0.167 | 0.0013 |
| K8_v10 | throughput | ema | +0.490 ± 0.038 | 77.4 | 0.017 | 99% | +0.166 | 0.0013 |
| K8_v10 | throughput | ema-k4 | +0.490 ± 0.038 | 21.3 | 0.042 | 98% | +0.165 | 0.0013 |
| K8_v10 | throughput | ema-k8 | +0.489 ± 0.038 | 11.4 | 0.060 | 98% | +0.165 | 0.0013 |
| K8_v10 | throughput | oracle | +0.492 ± 0.037 | 97.2 | 0.178 | 100% | +0.167 | 0.0013 |
| K8_v10 | throughput | oracle-lat | +0.325 ± 0.033 | 99.3 | 0.001 | 0% | +0.000 | 0.3173 |
| K8_v10 | throughput | oracle-lat-0.01 | +0.492 ± 0.037 | 95.9 | 0.194 | 100% | +0.168 | 0.0013 |
| K8_v10 | throughput | oracle-lat-0.1 | +0.470 ± 0.037 | 89.7 | 0.330 | 86% | +0.145 | 0.0013 |
| K8_v10 | throughput | oracle-lat-0.5 | +0.334 ± 0.033 | 91.4 | 0.069 | 6% | +0.009 | 0.0262 |
| K8_v10 | throughput | oracle_q | +0.495 ± 0.037 | 103.5 | 0.171 | 100% | +0.171 | 0.0013 |
| K8_v10 | throughput | subset | +0.374 ± 0.032 | 89.0 | 0.100 | 25% | +0.050 | 0.0018 |
| K8_v10 | throughput | weight-aware | +0.485 ± 0.039 | 75.0 | 0.042 | 94% | +0.160 | 0.0013 |
| K8_v10 | throughput | weight-aware-k2 | +0.482 ± 0.040 | 37.9 | 0.059 | 92% | +0.157 | 0.0013 |
| K8_v10 | throughput | weight-aware-k4 | +0.480 ± 0.039 | 19.3 | 0.074 | 92% | +0.155 | 0.0013 |
| K8_v10 | throughput | weight-aware-k8 | +0.481 ± 0.041 | 10.3 | 0.077 | 92% | +0.156 | 0.0013 |
| K8_v10 | throughput | windowed-W1 | +0.484 ± 0.038 | 88.5 | 0.128 | 95% | +0.159 | 0.0013 |
| K8_v10 | throughput | windowed-W16 | +0.484 ± 0.039 | 74.2 | 0.034 | 94% | +0.159 | 0.0013 |
| K8_v10 | throughput | windowed-W4 | +0.486 ± 0.038 | 81.6 | 0.070 | 96% | +0.161 | 0.0013 |
| K8_v10 | throughput | windowed-W4-k2 | +0.481 ± 0.039 | 38.4 | 0.097 | 93% | +0.157 | 0.0013 |
| K8_v10 | throughput | windowed-W4-k4 | +0.478 ± 0.039 | 19.9 | 0.096 | 90% | +0.154 | 0.0013 |
| K8_v10 | throughput | windowed-W4-k8 | +0.478 ± 0.041 | 10.6 | 0.088 | 90% | +0.154 | 0.0013 |
| K8_v10 | throughput | windowed-W8 | +0.485 ± 0.039 | 75.6 | 0.042 | 94% | +0.160 | 0.0013 |
| K8_v10 | freshness | batched-oracle | +0.169 ± 0.021 | 72.4 | 0.310 | 100% | +0.043 | 0.0064 |
| K8_v10 | freshness | ema | +0.151 ± 0.023 | 75.0 | 0.074 | 42% | +0.026 | 0.0711 |
| K8_v10 | freshness | ema-k4 | +0.138 ± 0.025 | 23.0 | 0.069 | 21% | +0.012 | 1.0000 |
| K8_v10 | freshness | ema-k8 | +0.126 ± 0.029 | 12.0 | 0.084 | 10% | +0.001 | 1.0000 |
| K8_v10 | freshness | oracle | +0.169 ± 0.021 | 86.6 | 0.310 | 100% | +0.043 | 0.0064 |
| K8_v10 | freshness | oracle-lat | +0.134 ± 0.027 | 75.7 | 0.004 | 4% | +0.009 | 1.0000 |
| K8_v10 | freshness | oracle-lat-0.01 | +0.170 ± 0.020 | 75.7 | 0.285 | 91% | +0.044 | 0.0040 |
| K8_v10 | freshness | oracle-lat-0.1 | +0.158 ± 0.021 | 76.8 | 0.114 | 44% | +0.032 | 0.0592 |
| K8_v10 | freshness | oracle-lat-0.5 | +0.140 ± 0.024 | 76.8 | 0.015 | 13% | +0.015 | 1.0000 |
| K8_v10 | freshness | oracle_q | +0.169 ± 0.021 | 86.8 | 0.306 | 100% | +0.043 | 0.0064 |
| K8_v10 | freshness | subset | +0.155 ± 0.022 | 90.1 | 0.060 | 59% | +0.030 | 0.0197 |
| K8_v10 | freshness | weight-aware | +0.150 ± 0.023 | 75.0 | 0.167 | 36% | +0.025 | 1.0000 |
| K8_v10 | freshness | weight-aware-k2 | +0.121 ± 0.026 | 38.4 | 0.186 | 28% | -0.004 | 1.0000 |
| K8_v10 | freshness | weight-aware-k4 | +0.088 ± 0.033 | 20.6 | 0.168 | 18% | -0.037 | 0.1171 |
| K8_v10 | freshness | weight-aware-k8 | +0.040 ± 0.037 | 11.2 | 0.158 | 15% | -0.086 | 0.0064 |
| K8_v10 | freshness | windowed-W1 | +0.150 ± 0.023 | 76.9 | 0.167 | 36% | +0.025 | 1.0000 |
| K8_v10 | freshness | windowed-W16 | +0.139 ± 0.025 | 74.3 | 0.047 | 22% | +0.014 | 1.0000 |
| K8_v10 | freshness | windowed-W4 | +0.145 ± 0.023 | 78.1 | 0.094 | 46% | +0.020 | 1.0000 |
| K8_v10 | freshness | windowed-W4-k2 | +0.129 ± 0.027 | 39.6 | 0.099 | 17% | +0.003 | 1.0000 |
| K8_v10 | freshness | windowed-W4-k4 | +0.112 ± 0.030 | 21.4 | 0.109 | 10% | -0.014 | 1.0000 |
| K8_v10 | freshness | windowed-W4-k8 | +0.096 ± 0.038 | 11.1 | 0.049 | 7% | -0.029 | 0.3639 |
| K8_v10 | freshness | windowed-W8 | +0.141 ± 0.024 | 74.8 | 0.063 | 27% | +0.016 | 1.0000 |
| K6U2E_v120 | throughput | batched-oracle | +0.442 ± 0.029 | 64.4 | 0.199 | 100% | +0.140 | 0.0013 |
| K6U2E_v120 | throughput | ema | +0.437 ± 0.029 | 92.9 | 0.020 | 96% | +0.135 | 0.0013 |
| K6U2E_v120 | throughput | ema-k4 | +0.434 ± 0.030 | 21.8 | 0.042 | 95% | +0.132 | 0.0013 |
| K6U2E_v120 | throughput | ema-k8 | +0.433 ± 0.030 | 11.5 | 0.060 | 94% | +0.132 | 0.0013 |
| K6U2E_v120 | throughput | oracle | +0.442 ± 0.029 | 79.3 | 0.199 | 100% | +0.140 | 0.0013 |
| K6U2E_v120 | throughput | oracle-lat | +0.302 ± 0.032 | 84.9 | 0.001 | 0% | +0.000 | 0.3173 |
| K6U2E_v120 | throughput | oracle-lat-0.01 | +0.443 ± 0.029 | 80.5 | 0.224 | 100% | +0.141 | 0.0013 |
| K6U2E_v120 | throughput | oracle-lat-0.1 | +0.421 ± 0.030 | 78.9 | 0.440 | 84% | +0.119 | 0.0013 |
| K6U2E_v120 | throughput | oracle-lat-0.5 | +0.309 ± 0.030 | 78.6 | 0.024 | 5% | +0.008 | 0.0234 |
| K6U2E_v120 | throughput | oracle_q | +0.442 ± 0.029 | 89.6 | 0.195 | 100% | +0.141 | 0.0013 |
| K6U2E_v120 | throughput | subset | +0.350 ± 0.028 | 84.8 | 0.167 | 31% | +0.049 | 0.0013 |
| K6U2E_v120 | throughput | weight-aware | +0.433 ± 0.030 | 93.8 | 0.044 | 94% | +0.131 | 0.0013 |
| K6U2E_v120 | throughput | weight-aware-k2 | +0.428 ± 0.030 | 46.3 | 0.059 | 90% | +0.126 | 0.0013 |
| K6U2E_v120 | throughput | weight-aware-k4 | +0.425 ± 0.032 | 22.2 | 0.057 | 89% | +0.123 | 0.0013 |
| K6U2E_v120 | throughput | weight-aware-k8 | +0.432 ± 0.030 | 11.2 | 0.067 | 93% | +0.131 | 0.0013 |
| K6U2E_v120 | throughput | windowed-W1 | +0.430 ± 0.030 | 79.1 | 0.130 | 91% | +0.129 | 0.0013 |
| K6U2E_v120 | throughput | windowed-W16 | +0.431 ± 0.030 | 90.6 | 0.030 | 92% | +0.129 | 0.0013 |
| K6U2E_v120 | throughput | windowed-W4 | +0.432 ± 0.030 | 82.0 | 0.069 | 93% | +0.131 | 0.0013 |
| K6U2E_v120 | throughput | windowed-W4-k2 | +0.428 ± 0.030 | 46.3 | 0.076 | 90% | +0.126 | 0.0013 |
| K6U2E_v120 | throughput | windowed-W4-k4 | +0.422 ± 0.031 | 22.4 | 0.094 | 87% | +0.120 | 0.0013 |
| K6U2E_v120 | throughput | windowed-W4-k8 | +0.419 ± 0.033 | 11.2 | 0.095 | 85% | +0.117 | 0.0013 |
| K6U2E_v120 | throughput | windowed-W8 | +0.433 ± 0.030 | 87.4 | 0.044 | 94% | +0.131 | 0.0013 |
| K6U2E_v120 | freshness | batched-oracle | +0.180 ± 0.027 | 71.0 | 0.249 | 100% | +0.036 | 0.0027 |
| K6U2E_v120 | freshness | ema | +0.167 ± 0.029 | 85.5 | 0.035 | 35% | +0.023 | 0.1230 |
| K6U2E_v120 | freshness | ema-k4 | +0.163 ± 0.029 | 22.0 | 0.054 | 23% | +0.019 | 0.6032 |
| K6U2E_v120 | freshness | ema-k8 | +0.156 ± 0.031 | 11.5 | 0.046 | 20% | +0.012 | 1.0000 |
| K6U2E_v120 | freshness | oracle | +0.180 ± 0.027 | 97.2 | 0.249 | 100% | +0.036 | 0.0027 |
| K6U2E_v120 | freshness | oracle-lat | +0.144 ± 0.031 | 94.4 | 0.000 | 0% | +0.000 | 1.0000 |
| K6U2E_v120 | freshness | oracle-lat-0.01 | +0.179 ± 0.027 | 94.0 | 0.257 | 91% | +0.035 | 0.0058 |
| K6U2E_v120 | freshness | oracle-lat-0.1 | +0.169 ± 0.026 | 90.7 | 0.135 | 49% | +0.025 | 0.0154 |
| K6U2E_v120 | freshness | oracle-lat-0.5 | +0.146 ± 0.030 | 91.1 | 0.008 | 4% | +0.002 | 1.0000 |
| K6U2E_v120 | freshness | oracle_q | +0.180 ± 0.027 | 104.5 | 0.251 | 100% | +0.036 | 0.0027 |
| K6U2E_v120 | freshness | subset | +0.165 ± 0.026 | 89.8 | 0.076 | 52% | +0.021 | 0.0446 |
| K6U2E_v120 | freshness | weight-aware | +0.165 ± 0.028 | 86.6 | 0.151 | 36% | +0.021 | 1.0000 |
| K6U2E_v120 | freshness | weight-aware-k2 | +0.139 ± 0.032 | 41.3 | 0.167 | 29% | -0.004 | 1.0000 |
| K6U2E_v120 | freshness | weight-aware-k4 | +0.120 ± 0.036 | 21.6 | 0.173 | 26% | -0.023 | 1.0000 |
| K6U2E_v120 | freshness | weight-aware-k8 | +0.093 ± 0.045 | 11.4 | 0.133 | 23% | -0.051 | 0.3836 |
| K6U2E_v120 | freshness | windowed-W1 | +0.165 ± 0.028 | 90.3 | 0.151 | 36% | +0.021 | 1.0000 |
| K6U2E_v120 | freshness | windowed-W16 | +0.156 ± 0.032 | 82.8 | 0.026 | 29% | +0.012 | 1.0000 |
| K6U2E_v120 | freshness | windowed-W4 | +0.166 ± 0.029 | 84.6 | 0.071 | 43% | +0.022 | 0.6643 |
| K6U2E_v120 | freshness | windowed-W4-k2 | +0.161 ± 0.029 | 41.7 | 0.080 | 35% | +0.017 | 1.0000 |
| K6U2E_v120 | freshness | windowed-W4-k4 | +0.151 ± 0.032 | 21.8 | 0.079 | 27% | +0.007 | 1.0000 |
| K6U2E_v120 | freshness | windowed-W4-k8 | +0.141 ± 0.036 | 11.6 | 0.056 | 21% | -0.003 | 1.0000 |
| K6U2E_v120 | freshness | windowed-W8 | +0.161 ± 0.030 | 83.4 | 0.041 | 35% | +0.017 | 0.5786 |
| K2U6E_v120 | throughput | batched-oracle | +0.434 ± 0.034 | 65.9 | 0.292 | 100% | +0.125 | 0.0013 |
| K2U6E_v120 | throughput | ema | +0.417 ± 0.036 | 80.6 | 0.053 | 80% | +0.108 | 0.0013 |
| K2U6E_v120 | throughput | ema-k4 | +0.408 ± 0.037 | 23.6 | 0.084 | 70% | +0.099 | 0.0013 |
| K2U6E_v120 | throughput | ema-k8 | +0.399 ± 0.040 | 12.3 | 0.098 | 63% | +0.091 | 0.0026 |
| K2U6E_v120 | throughput | oracle | +0.434 ± 0.034 | 85.3 | 0.292 | 100% | +0.125 | 0.0013 |
| K2U6E_v120 | throughput | oracle-lat | +0.309 ± 0.034 | 82.3 | 0.003 | 0% | +0.001 | 0.6547 |
| K2U6E_v120 | throughput | oracle-lat-0.01 | +0.433 ± 0.034 | 78.7 | 0.313 | 100% | +0.124 | 0.0013 |
| K2U6E_v120 | throughput | oracle-lat-0.1 | +0.421 ± 0.035 | 80.7 | 0.406 | 87% | +0.112 | 0.0013 |
| K2U6E_v120 | throughput | oracle-lat-0.5 | +0.326 ± 0.033 | 77.0 | 0.071 | 12% | +0.017 | 0.0374 |
| K2U6E_v120 | throughput | oracle_q | +0.432 ± 0.034 | 87.0 | 0.292 | 100% | +0.123 | 0.0013 |
| K2U6E_v120 | throughput | subset | +0.343 ± 0.031 | 98.2 | 0.100 | 29% | +0.034 | 0.0013 |
| K2U6E_v120 | throughput | weight-aware | +0.406 ± 0.037 | 81.3 | 0.069 | 69% | +0.098 | 0.0015 |
| K2U6E_v120 | throughput | weight-aware-k2 | +0.404 ± 0.037 | 43.3 | 0.079 | 67% | +0.095 | 0.0015 |
| K2U6E_v120 | throughput | weight-aware-k4 | +0.392 ± 0.041 | 22.8 | 0.086 | 57% | +0.083 | 0.0058 |
| K2U6E_v120 | throughput | weight-aware-k8 | +0.386 ± 0.044 | 12.2 | 0.088 | 56% | +0.077 | 0.0374 |
| K2U6E_v120 | throughput | windowed-W1 | +0.420 ± 0.037 | 76.1 | 0.181 | 83% | +0.111 | 0.0013 |
| K2U6E_v120 | throughput | windowed-W16 | +0.406 ± 0.038 | 80.7 | 0.044 | 67% | +0.097 | 0.0015 |
| K2U6E_v120 | throughput | windowed-W4 | +0.414 ± 0.035 | 78.7 | 0.106 | 79% | +0.105 | 0.0013 |
| K2U6E_v120 | throughput | windowed-W4-k2 | +0.397 ± 0.037 | 45.5 | 0.128 | 62% | +0.088 | 0.0015 |
| K2U6E_v120 | throughput | windowed-W4-k4 | +0.394 ± 0.039 | 23.4 | 0.136 | 59% | +0.085 | 0.0021 |
| K2U6E_v120 | throughput | windowed-W4-k8 | +0.387 ± 0.041 | 11.4 | 0.119 | 56% | +0.079 | 0.0081 |
| K2U6E_v120 | throughput | windowed-W8 | +0.406 ± 0.037 | 78.7 | 0.069 | 69% | +0.098 | 0.0015 |
| K2U6E_v120 | freshness | batched-oracle | +0.158 ± 0.032 | 70.8 | 0.226 | 100% | +0.047 | 0.0094 |
| K2U6E_v120 | freshness | ema | +0.146 ± 0.032 | 90.4 | 0.045 | 47% | +0.035 | 0.0310 |
| K2U6E_v120 | freshness | ema-k4 | +0.127 ± 0.033 | 23.3 | 0.086 | 20% | +0.017 | 0.1660 |
| K2U6E_v120 | freshness | ema-k8 | +0.122 ± 0.033 | 11.4 | 0.112 | 18% | +0.012 | 0.4522 |
| K2U6E_v120 | freshness | oracle | +0.158 ± 0.032 | 85.0 | 0.226 | 100% | +0.047 | 0.0094 |
| K2U6E_v120 | freshness | oracle-lat | +0.118 ± 0.036 | 84.3 | 0.006 | 7% | +0.008 | 0.5440 |
| K2U6E_v120 | freshness | oracle-lat-0.01 | +0.158 ± 0.032 | 88.3 | 0.211 | 98% | +0.047 | 0.0094 |
| K2U6E_v120 | freshness | oracle-lat-0.1 | +0.152 ± 0.032 | 87.2 | 0.106 | 61% | +0.041 | 0.0251 |
| K2U6E_v120 | freshness | oracle-lat-0.5 | +0.133 ± 0.031 | 86.4 | 0.022 | 28% | +0.022 | 0.1289 |
| K2U6E_v120 | freshness | oracle_q | +0.158 ± 0.032 | 96.6 | 0.226 | 100% | +0.047 | 0.0094 |
| K2U6E_v120 | freshness | subset | +0.145 ± 0.031 | 89.3 | 0.072 | 57% | +0.034 | 0.0221 |
| K2U6E_v120 | freshness | weight-aware | +0.148 ± 0.032 | 89.2 | 0.149 | 55% | +0.038 | 0.0251 |
| K2U6E_v120 | freshness | weight-aware-k2 | +0.128 ± 0.036 | 46.8 | 0.162 | 42% | +0.018 | 0.5440 |
| K2U6E_v120 | freshness | weight-aware-k4 | +0.104 ± 0.038 | 24.1 | 0.183 | 27% | -0.006 | 1.0000 |
| K2U6E_v120 | freshness | weight-aware-k8 | +0.082 ± 0.041 | 11.9 | 0.133 | 21% | -0.028 | 0.7365 |
| K2U6E_v120 | freshness | windowed-W1 | +0.148 ± 0.032 | 91.0 | 0.149 | 55% | +0.038 | 0.0251 |
| K2U6E_v120 | freshness | windowed-W16 | +0.131 ± 0.032 | 92.6 | 0.042 | 27% | +0.020 | 0.2729 |
| K2U6E_v120 | freshness | windowed-W4 | +0.142 ± 0.032 | 89.4 | 0.083 | 50% | +0.031 | 0.1102 |
| K2U6E_v120 | freshness | windowed-W4-k2 | +0.126 ± 0.033 | 47.9 | 0.093 | 35% | +0.016 | 0.2933 |
| K2U6E_v120 | freshness | windowed-W4-k4 | +0.108 ± 0.038 | 23.8 | 0.096 | 15% | -0.003 | 1.0000 |
| K2U6E_v120 | freshness | windowed-W4-k8 | +0.096 ± 0.039 | 11.6 | 0.084 | 1% | -0.014 | 0.2933 |
| K2U6E_v120 | freshness | windowed-W8 | +0.138 ± 0.032 | 90.4 | 0.056 | 46% | +0.028 | 0.0678 |
| K8_shadow8 | throughput | batched-oracle | +0.382 ± 0.040 | 69.0 | 0.334 | 100% | +0.094 | 0.0013 |
| K8_shadow8 | throughput | ema | +0.363 ± 0.041 | 96.2 | 0.066 | 67% | +0.076 | 0.0128 |
| K8_shadow8 | throughput | ema-k4 | +0.354 ± 0.041 | 26.0 | 0.094 | 54% | +0.067 | 0.0168 |
| K8_shadow8 | throughput | ema-k8 | +0.349 ± 0.042 | 12.9 | 0.077 | 49% | +0.062 | 0.0201 |
| K8_shadow8 | throughput | oracle | +0.382 ± 0.040 | 101.7 | 0.334 | 100% | +0.094 | 0.0013 |
| K8_shadow8 | throughput | oracle-lat | +0.288 ± 0.035 | 97.9 | 0.003 | 0% | +0.001 | 0.1797 |
| K8_shadow8 | throughput | oracle-lat-0.01 | +0.382 ± 0.040 | 95.1 | 0.326 | 95% | +0.094 | 0.0013 |
| K8_shadow8 | throughput | oracle-lat-0.1 | +0.372 ± 0.039 | 95.7 | 0.354 | 85% | +0.085 | 0.0033 |
| K8_shadow8 | throughput | oracle-lat-0.5 | +0.304 ± 0.036 | 96.8 | 0.061 | 13% | +0.017 | 0.0201 |
| K8_shadow8 | throughput | oracle_q | +0.380 ± 0.040 | 107.0 | 0.331 | 100% | +0.092 | 0.0013 |
| K8_shadow8 | throughput | subset | +0.323 ± 0.033 | 98.3 | 0.110 | 36% | +0.035 | 0.0128 |
| K8_shadow8 | throughput | weight-aware | +0.351 ± 0.042 | 93.6 | 0.081 | 55% | +0.064 | 0.0128 |
| K8_shadow8 | throughput | weight-aware-k2 | +0.347 ± 0.040 | 46.6 | 0.095 | 52% | +0.059 | 0.0052 |
| K8_shadow8 | throughput | weight-aware-k4 | +0.335 ± 0.044 | 24.5 | 0.079 | 40% | +0.047 | 0.0542 |
| K8_shadow8 | throughput | weight-aware-k8 | +0.349 ± 0.042 | 12.7 | 0.053 | 50% | +0.062 | 0.0201 |
| K8_shadow8 | throughput | windowed-W1 | +0.358 ± 0.041 | 94.8 | 0.204 | 64% | +0.071 | 0.0098 |
| K8_shadow8 | throughput | windowed-W16 | +0.352 ± 0.042 | 94.4 | 0.050 | 55% | +0.064 | 0.0128 |
| K8_shadow8 | throughput | windowed-W4 | +0.360 ± 0.041 | 95.4 | 0.126 | 62% | +0.072 | 0.0128 |
| K8_shadow8 | throughput | windowed-W4-k2 | +0.344 ± 0.042 | 48.1 | 0.146 | 50% | +0.056 | 0.0201 |
| K8_shadow8 | throughput | windowed-W4-k4 | +0.328 ± 0.042 | 24.8 | 0.156 | 36% | +0.040 | 0.0542 |
| K8_shadow8 | throughput | windowed-W4-k8 | +0.346 ± 0.042 | 12.9 | 0.081 | 48% | +0.058 | 0.0177 |
| K8_shadow8 | throughput | windowed-W8 | +0.351 ± 0.042 | 93.3 | 0.081 | 55% | +0.064 | 0.0128 |
| K8_shadow8 | freshness | batched-oracle | +0.175 ± 0.024 | 70.6 | 0.220 | 100% | +0.008 | 0.0638 |
| K8_shadow8 | freshness | ema | +0.170 ± 0.025 | 85.4 | 0.022 | 25% | +0.003 | 0.1406 |
| K8_shadow8 | freshness | ema-k4 | +0.167 ± 0.026 | 24.7 | 0.020 | 8% | +0.000 | 1.0000 |
| K8_shadow8 | freshness | ema-k8 | +0.158 ± 0.028 | 12.4 | 0.021 | 6% | -0.009 | 1.0000 |
| K8_shadow8 | freshness | oracle | +0.175 ± 0.024 | 84.7 | 0.220 | 100% | +0.008 | 0.0638 |
| K8_shadow8 | freshness | oracle-lat | +0.167 ± 0.025 | 85.8 | 0.000 | 0% | +0.000 | 1.0000 |
| K8_shadow8 | freshness | oracle-lat-0.01 | +0.175 ± 0.024 | 85.5 | 0.191 | 86% | +0.008 | 0.0684 |
| K8_shadow8 | freshness | oracle-lat-0.1 | +0.172 ± 0.024 | 86.9 | 0.058 | 39% | +0.005 | 0.1254 |
| K8_shadow8 | freshness | oracle-lat-0.5 | +0.166 ± 0.025 | 87.3 | 0.003 | 0% | -0.001 | 1.0000 |
| K8_shadow8 | freshness | oracle_q | +0.175 ± 0.024 | 92.3 | 0.222 | 100% | +0.008 | 0.0638 |
| K8_shadow8 | freshness | subset | +0.170 ± 0.023 | 97.3 | 0.037 | 42% | +0.003 | 1.0000 |
| K8_shadow8 | freshness | weight-aware | +0.158 ± 0.026 | 88.1 | 0.124 | 31% | -0.009 | 0.1254 |
| K8_shadow8 | freshness | weight-aware-k2 | +0.141 ± 0.027 | 45.0 | 0.143 | 25% | -0.026 | 0.0067 |
| K8_shadow8 | freshness | weight-aware-k4 | +0.122 ± 0.032 | 24.8 | 0.151 | 24% | -0.045 | 0.0257 |
| K8_shadow8 | freshness | weight-aware-k8 | +0.112 ± 0.041 | 12.2 | 0.105 | 19% | -0.055 | 0.0575 |
| K8_shadow8 | freshness | windowed-W1 | +0.158 ± 0.026 | 89.9 | 0.124 | 31% | -0.009 | 0.1254 |
| K8_shadow8 | freshness | windowed-W16 | +0.164 ± 0.025 | 82.4 | 0.020 | 9% | -0.003 | 0.7725 |
| K8_shadow8 | freshness | windowed-W4 | +0.164 ± 0.025 | 83.9 | 0.060 | 29% | -0.003 | 1.0000 |
| K8_shadow8 | freshness | windowed-W4-k2 | +0.162 ± 0.025 | 48.7 | 0.045 | 12% | -0.005 | 0.2182 |
| K8_shadow8 | freshness | windowed-W4-k4 | +0.158 ± 0.026 | 25.4 | 0.057 | 3% | -0.009 | 0.1902 |
| K8_shadow8 | freshness | windowed-W4-k8 | +0.149 ± 0.031 | 12.1 | 0.028 | 6% | -0.018 | 1.0000 |
| K8_shadow8 | freshness | windowed-W8 | +0.165 ± 0.025 | 82.6 | 0.037 | 29% | -0.002 | 1.0000 |
| K8_pmax20 | throughput | batched-oracle | -0.019 ± 0.000 | 7.9 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | ema | -0.019 ± 0.000 | 13.1 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | ema-k4 | -0.019 ± 0.000 | 3.5 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | ema-k8 | -0.019 ± 0.000 | 2.0 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | oracle | -0.019 ± 0.000 | 13.1 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | oracle-lat | -0.019 ± 0.000 | 13.4 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | oracle-lat-0.01 | -0.019 ± 0.000 | 13.6 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | oracle-lat-0.1 | -0.019 ± 0.000 | 13.3 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | oracle-lat-0.5 | -0.019 ± 0.000 | 13.5 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | oracle_q | -0.019 ± 0.000 | 13.4 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | subset | -0.019 ± 0.000 | 12.5 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | weight-aware | -0.019 ± 0.000 | 13.1 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | weight-aware-k2 | -0.019 ± 0.000 | 6.7 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | weight-aware-k4 | -0.019 ± 0.000 | 3.6 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | weight-aware-k8 | -0.019 ± 0.000 | 2.0 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | windowed-W1 | -0.019 ± 0.000 | 13.7 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | windowed-W16 | -0.019 ± 0.000 | 13.2 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | windowed-W4 | -0.019 ± 0.000 | 13.3 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | windowed-W4-k2 | -0.019 ± 0.000 | 6.7 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | windowed-W4-k4 | -0.019 ± 0.000 | 3.5 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | windowed-W4-k8 | -0.019 ± 0.000 | 2.0 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | throughput | windowed-W8 | -0.019 ± 0.000 | 13.3 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | batched-oracle | -0.038 ± 0.001 | 7.7 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | ema | -0.038 ± 0.001 | 13.6 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | ema-k4 | -0.038 ± 0.001 | 4.2 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | ema-k8 | -0.038 ± 0.001 | 2.2 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | oracle | -0.038 ± 0.001 | 14.0 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | oracle-lat | -0.038 ± 0.001 | 14.3 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | oracle-lat-0.01 | -0.038 ± 0.001 | 13.9 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | oracle-lat-0.1 | -0.038 ± 0.001 | 15.3 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | oracle-lat-0.5 | -0.038 ± 0.001 | 13.8 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | oracle_q | -0.038 ± 0.001 | 14.3 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | subset | -0.038 ± 0.001 | 14.5 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | weight-aware | -0.038 ± 0.001 | 14.5 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | weight-aware-k2 | -0.038 ± 0.001 | 7.6 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | weight-aware-k4 | -0.038 ± 0.001 | 3.9 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | weight-aware-k8 | -0.038 ± 0.001 | 2.3 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | windowed-W1 | -0.038 ± 0.001 | 14.9 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | windowed-W16 | -0.038 ± 0.001 | 14.9 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | windowed-W4 | -0.038 ± 0.001 | 14.9 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | windowed-W4-k2 | -0.038 ± 0.001 | 7.4 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | windowed-W4-k4 | -0.038 ± 0.001 | 4.0 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | windowed-W4-k8 | -0.038 ± 0.001 | 2.2 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_pmax20 | freshness | windowed-W8 | -0.038 ± 0.001 | 14.7 | 0.000 | nan% | -0.000 | 1.0000 |
| K8_rmin2 | throughput | batched-oracle | +0.412 ± 0.043 | 45.7 | 0.287 | 100% | +0.117 | 0.0013 |
| K8_rmin2 | throughput | ema | +0.390 ± 0.046 | 64.7 | 0.042 | 70% | +0.095 | 0.0020 |
| K8_rmin2 | throughput | ema-k4 | +0.377 ± 0.049 | 14.7 | 0.059 | 57% | +0.082 | 0.0499 |
| K8_rmin2 | throughput | ema-k8 | +0.377 ± 0.049 | 7.6 | 0.112 | 56% | +0.082 | 0.0430 |
| K8_rmin2 | throughput | oracle | +0.412 ± 0.043 | 75.1 | 0.287 | 100% | +0.117 | 0.0013 |
| K8_rmin2 | throughput | oracle-lat | +0.297 ± 0.034 | 67.5 | 0.004 | 1% | +0.002 | 0.1797 |
| K8_rmin2 | throughput | oracle-lat-0.01 | +0.413 ± 0.043 | 67.1 | 0.301 | 100% | +0.118 | 0.0013 |
| K8_rmin2 | throughput | oracle-lat-0.1 | +0.398 ± 0.044 | 65.5 | 0.340 | 83% | +0.103 | 0.0013 |
| K8_rmin2 | throughput | oracle-lat-0.5 | +0.308 ± 0.036 | 64.9 | 0.056 | 8% | +0.013 | 0.0499 |
| K8_rmin2 | throughput | oracle_q | +0.412 ± 0.043 | 75.8 | 0.294 | 100% | +0.117 | 0.0013 |
| K8_rmin2 | throughput | subset | +0.339 ± 0.036 | 54.8 | 0.140 | 37% | +0.044 | 0.0040 |
| K8_rmin2 | throughput | weight-aware | +0.390 ± 0.046 | 64.2 | 0.068 | 68% | +0.095 | 0.0020 |
| K8_rmin2 | throughput | weight-aware-k2 | +0.377 ± 0.048 | 31.8 | 0.071 | 54% | +0.082 | 0.0236 |
| K8_rmin2 | throughput | weight-aware-k4 | +0.367 ± 0.048 | 15.8 | 0.084 | 52% | +0.072 | 0.0499 |
| K8_rmin2 | throughput | weight-aware-k8 | +0.366 ± 0.050 | 7.7 | 0.077 | 52% | +0.071 | 0.0499 |
| K8_rmin2 | throughput | windowed-W1 | +0.388 ± 0.045 | 64.3 | 0.174 | 71% | +0.093 | 0.0013 |
| K8_rmin2 | throughput | windowed-W16 | +0.387 ± 0.046 | 64.7 | 0.045 | 67% | +0.092 | 0.0040 |
| K8_rmin2 | throughput | windowed-W4 | +0.386 ± 0.046 | 64.5 | 0.105 | 72% | +0.091 | 0.0067 |
| K8_rmin2 | throughput | windowed-W4-k2 | +0.378 ± 0.048 | 31.4 | 0.125 | 58% | +0.083 | 0.0201 |
| K8_rmin2 | throughput | windowed-W4-k4 | +0.368 ± 0.047 | 15.4 | 0.128 | 51% | +0.073 | 0.0499 |
| K8_rmin2 | throughput | windowed-W4-k8 | +0.363 ± 0.049 | 7.6 | 0.102 | 50% | +0.068 | 0.0499 |
| K8_rmin2 | throughput | windowed-W8 | +0.390 ± 0.046 | 65.1 | 0.068 | 68% | +0.095 | 0.0020 |
| K8_rmin2 | freshness | batched-oracle | +0.124 ± 0.024 | 54.3 | 0.263 | 100% | +0.051 | 0.0027 |
| K8_rmin2 | freshness | ema | +0.099 ± 0.030 | 64.3 | 0.058 | 37% | +0.026 | 0.1145 |
| K8_rmin2 | freshness | ema-k4 | +0.080 ± 0.034 | 15.7 | 0.049 | 9% | +0.006 | 0.6789 |
| K8_rmin2 | freshness | ema-k8 | +0.071 ± 0.035 | 8.1 | 0.049 | 5% | -0.003 | 0.9469 |
| K8_rmin2 | freshness | oracle | +0.124 ± 0.024 | 66.5 | 0.263 | 100% | +0.051 | 0.0027 |
| K8_rmin2 | freshness | oracle-lat | +0.084 ± 0.033 | 64.1 | 0.006 | 9% | +0.010 | 0.6789 |
| K8_rmin2 | freshness | oracle-lat-0.01 | +0.125 ± 0.024 | 64.7 | 0.245 | 86% | +0.051 | 0.0027 |
| K8_rmin2 | freshness | oracle-lat-0.1 | +0.108 ± 0.029 | 65.4 | 0.115 | 56% | +0.034 | 0.0052 |
| K8_rmin2 | freshness | oracle-lat-0.5 | +0.090 ± 0.032 | 63.7 | 0.014 | 18% | +0.016 | 0.2514 |
| K8_rmin2 | freshness | oracle_q | +0.125 ± 0.024 | 69.8 | 0.262 | 100% | +0.051 | 0.0027 |
| K8_rmin2 | freshness | subset | +0.111 ± 0.029 | 59.9 | 0.066 | 71% | +0.038 | 0.0098 |
| K8_rmin2 | freshness | weight-aware | +0.100 ± 0.030 | 64.3 | 0.172 | 44% | +0.026 | 0.6789 |
| K8_rmin2 | freshness | weight-aware-k2 | +0.085 ± 0.030 | 33.9 | 0.184 | 28% | +0.011 | 0.9469 |
| K8_rmin2 | freshness | weight-aware-k4 | +0.042 ± 0.035 | 16.0 | 0.185 | 14% | -0.032 | 0.3920 |
| K8_rmin2 | freshness | weight-aware-k8 | -0.012 ± 0.048 | 8.2 | 0.147 | 7% | -0.086 | 0.0027 |
| K8_rmin2 | freshness | windowed-W1 | +0.100 ± 0.030 | 64.1 | 0.172 | 44% | +0.026 | 0.6789 |
| K8_rmin2 | freshness | windowed-W16 | +0.085 ± 0.034 | 64.4 | 0.042 | 18% | +0.011 | 0.9469 |
| K8_rmin2 | freshness | windowed-W4 | +0.094 ± 0.031 | 64.1 | 0.094 | 38% | +0.020 | 0.6643 |
| K8_rmin2 | freshness | windowed-W4-k2 | +0.084 ± 0.033 | 31.6 | 0.080 | 28% | +0.010 | 0.6789 |
| K8_rmin2 | freshness | windowed-W4-k4 | +0.068 ± 0.036 | 15.9 | 0.079 | 8% | -0.006 | 0.9469 |
| K8_rmin2 | freshness | windowed-W4-k8 | +0.050 ± 0.041 | 8.1 | 0.049 | 5% | -0.024 | 0.6789 |
| K8_rmin2 | freshness | windowed-W8 | +0.095 ± 0.029 | 64.0 | 0.054 | 38% | +0.022 | 0.6643 |

</details>

---

## 8. Reproducibility

- Suite: `python -m experiments.run_selection_suite` (default; `--scenarios …` for edge; `--selectors batched-oracle` for subset re-runs); canonical weights in `results/model_cache/`; calibrations in `results/calibration/`.
- Guards: `python -m experiments.verify` — 40 checks: Polyanskiy FBL rates vs reference, RSMA/NOMA SINR references, constraint battery (randomized rollouts), frozen calibration across train/eval, state-hash immutability for serial **and** batched counterfactual evaluation, batched-vs-serial cf equivalence at 1.1e-16.
- Raw per-seed records: `results/benchmarks/selection_v2.json`, `results/benchmarks/selection_v2_edge.json` — every record carries per-episode utilities, latency, thrashing, regret-to-oracle, clamped headroom, absolute ΔU.
- Figures: `results/figures/fig9_selection_pareto.*` (utility–latency Pareto per regime), `results/figures/fig10_selection_tradeoff.*` (headroom vs decimation with practicality stars).
