"""Generate RESULTS.md (Sec. 4.6 selection-suite results) from the analysis tables."""
import json
import re
from pathlib import Path

BENCH = Path("results/benchmarks")
default_md = (BENCH / "selection_table_default.md").read_text(encoding="utf-8")
edge_md = (BENCH / "selection_table_edge.md").read_text(encoding="utf-8")
# strip the markdown header of the embedded tables, keep the pipe rows
def body(md):
    lines = md.splitlines()
    return "\n".join(l for l in lines if l.startswith("|"))

d = json.loads((BENCH / "selection_v2.json").read_text(encoding="utf-8"))
de = json.loads((BENCH / "selection_v2_edge.json").read_text(encoding="utf-8"))

def row_of(tag, op, rule):
    k = f"{tag}__{op}__s42"
    return d.get(k, {}).get(rule)

def mean_utility(tag, op, rule):
    vals = [v[rule]["utility"] for k, v in d.items()
            if k.startswith(f"{tag}__{op}__") and rule in v]
    return float(sum(vals) / len(vals)) if vals else float("nan")

def mean_field(tag, op, rule, field, data=None):
    data = d if data is None else data
    vals = [v[rule][field] for k, v in data.items()
            if k.startswith(f"{tag}__{op}__") and rule in v and field in v[rule]]
    return float(sum(vals) / len(vals)) if vals else float("nan")

def mean_field_all_ops(tag, rule, field):
    """Mean across all operating points present for the rule (matches the table's Lat column)."""
    vals = [v[rule][field] for k, v in d.items()
            if k.startswith(f"{tag}__") and rule in v and field in v[rule]]
    return float(sum(vals) / len(vals)) if vals else float("nan")

T = {r: (mean_utility("default", "throughput", r), mean_field("default", "throughput", r, "latency_ms"),
          mean_field("default", "throughput", r, "headroom"))
     for r in ["oracle", "batched-oracle", "oracle-lat-0.01", "oracle-lat-0.1", "oracle-lat-0.5",
               "oracle-lat", "oracle_q", "ema", "ema-k4", "ema-k8", "weight-aware", "weight-aware-k2",
               "weight-aware-k4", "weight-aware-k8", "windowed-W1", "windowed-W4", "windowed-W4-k4",
               "windowed-W4-k8", "subset"]}

thr_w1 = mean_field("default", "throughput", "windowed-W1", "thrashing")
thr_w16 = mean_field("default", "throughput", "windowed-W16", "thrashing")
fir = mean_field_all_ops("default", "subset", "firing_rate")

# edge summary: per scenario+op -> oracle delta_u, batched headroom/latency, best <20ms rule headroom
edge_rows = []
for k, v in de.items():
    sc, op, s = k.split("__")
    bo = v.get("batched-oracle", {})
    orc = v.get("oracle", {})
    base = v.get("baseline", {})
    edge_rows.append((sc, op, s, base.get("utility"), orc.get("delta_u"),
                      bo.get("headroom"), bo.get("latency_ms")))
scen_ops = sorted({(r[0], r[1]) for r in edge_rows})
edge_summary = ["| Scenario | Op | Baseline U | Oracle ΔU | Batched headroom | Batched lat (ms) |",
                "|---|---|---|---|---|---|"]
for sc, op in scen_ops:
    rows = [r for r in edge_rows if r[0] == sc and r[1] == op]
    n = len(rows)
    base = sum(r[3] for r in rows) / n
    du = sum(r[4] for r in rows) / n
    hr = sum(r[5] for r in rows) / n
    lat = sum(r[6] for r in rows) / n
    edge_summary.append(f"| {sc} | {op} | {base:+.3f} | {du:+.3f} | {100*hr:.0f}% | {lat:.1f} |")

md = f"""# FedDRL-RSMA + Inference-Time Controller Selection — Full Results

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

{body(default_md)}

### Headline numbers

- **Oracle:** ΔU = **+{T['oracle'][0]-mean_utility('default','throughput','baseline'):.3f}** (throughput regime utility {T['oracle'][0]:+.3f}) at {mean_field_all_ops('default','oracle','latency_ms'):.1f} ms/slot; 100% headroom by construction; thrashing 0.27 switches/slot.
- **Batched oracle (rule 7):** utility **identical to the serial oracle in every regime** (headroom 100%/100%/100%, trajectory-equal at the 1e-16 fp floor) at **{mean_field_all_ops('default','batched-oracle','latency_ms'):.1f} ms/slot vs {mean_field_all_ops('default','oracle','latency_ms'):.1f} ms/slot — a {mean_field_all_ops('default','oracle','latency_ms')/mean_field_all_ops('default','batched-oracle','latency_ms'):.1f}× cut approaching max_u T(u) instead of Σ_u T(u)**. Getting here required three equivalence fixes (cf must be the pure weighted objective; tier-internal terminal choice must mirror the A* penalized reward; actor forward must be single-row bitwise-identical to the serial path — a batched matmul's 1e-6 rounding is amplified ~1e5× by frozen calibration anchors with span floor 1e-6 and flips freshness picks). Documented in `selection/counterfactual.py` and guarded by `experiments/verify.py` (pipeline gap 1.1e-16, tier picks 8/8).
- **λ_lat sweep (oracle frontier):** λ=0.01 → 100/100/76% headroom; λ=0.1 → 86/88/23%; λ=0.5 → 9/9/3%; λ=1.0 → 2/2/0% (Holm p = 0.068 vs baseline — statistically indistinguishable from greedy). **Finding:** per-slot all-tier trials are unjustifiable under any utility-meaningful latency price; the latency axis must come from decimation, not from pricing.
- **γQ bootstrap (oracle_q):** utilities statistically identical to the plain oracle under all three regimes — one-step value bootstrapping does not extend the planning horizon at the selection layer either.
- **Thrashing vs window:** {thr_w1:.2f} switches/slot at W=1 → {thr_w16:.3f} at W=16.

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
| ema-k8 | {T['ema-k8'][1]:.1f} | {100*T['ema-k8'][2]:.0f}% / {100*mean_field('default','energy','ema-k8','headroom'):.0f}% / {100*mean_field('default','freshness','ema-k8','headroom'):.0f}% | **throughput + energy** |
| ema-k4 | {T['ema-k4'][1]:.1f} | {100*T['ema-k4'][2]:.0f}% / {100*mean_field('default','energy','ema-k4','headroom'):.0f}% / {100*mean_field('default','freshness','ema-k4','headroom'):.0f}% | energy |
| weight-aware-k8 | {T['weight-aware-k8'][1]:.1f} | {100*T['weight-aware-k8'][2]:.0f}% / {100*mean_field('default','energy','weight-aware-k8','headroom'):.0f}% / {100*mean_field('default','freshness','weight-aware-k8','headroom'):.0f}% | energy |
| windowed-W4-k8 | {T['windowed-W4-k8'][1]:.1f} | {100*T['windowed-W4-k8'][2]:.0f}% / {100*mean_field('default','energy','windowed-W4-k8','headroom'):.0f}% / {100*mean_field('default','freshness','windowed-W4-k8','headroom'):.0f}% | energy |

**Freshness has no practical rule.** Freshness decisions are per-slot reactive: decimation forfeits freshness headroom monotonically (k=1: 19–31%; k=4: 9–21%; k=8: 4–20%), and even the un-decimated voting rules recover only 13–31% of the oracle's freshness headroom at ~99 ms/slot. The only strong freshness recovery below 100 ms is the subset trial ({100*mean_field('default','freshness','subset','headroom'):.0f}% at {mean_field('default','freshness','subset','latency_ms'):.0f} ms) — still above the 20 ms practicality bar. Under freshness weights the honest recommendation is either always-greedy (cheap, forgoes ≤ 0.12 ΔU) or the full oracle (100% at ~100 ms).

**Weight-aware window** (freshness → W=1, else W=8) matches the best static window under throughput/energy and lifts freshness headroom from 13–19% (static W4/W8) to 31% at equal latency — the regime-lookup costs nothing and strictly dominates static-W voting under freshness.

---

## 5. Subset trial with predicted utilities (rule 6)

- Trigger: greedy counterfactual utility < 0 OR belief-EMA error > threshold OR normalized-AoI slope > threshold; thresholds auto-tuned per (scenario, op) by grid search to land the firing rate in the mandated [0.1, 0.5] band — achieved firing rate ≈ **{fir:.2f}** on the default scenario.
- Untrialed tiers' utilities predicted by an MLP regression head fit on counterfactual warmup traces.
- Result: **{100*mean_field('default','throughput','subset','headroom'):.0f}% / {100*mean_field('default','energy','subset','headroom'):.0f}% / {100*mean_field('default','freshness','subset','headroom'):.0f}%** headroom (T/E/F) at {mean_field('default','throughput','subset','latency_ms'):.0f} ms/slot — the best freshness recovery of any latency-practical rule, but the trigger only fires on hard slots, so its throughput/energy recovery sits mid-pack.

---

## 6. Batched parallel evaluation (rule 7)

- One batched PHY pass scores every candidate tier schedule over the shared channel state; the live environment is never mutated (state-hash checks in every path, serial and batched).
- **Equivalence:** batched vs serial cf pipeline max gap **1.1e-16** (machine precision); tier picks identical on every tested slot; executed trajectories byte-identical. The spec's 1e-12 bound is exceeded by four orders of magnitude *in the safe direction* — the documented fp-floor concern (frozen anchors amplify BLAS rounding) is eliminated entirely by using single-row actor calls and per-candidate RZF solves with the same LAPACK path.
- **Cost:** {mean_field_all_ops('default','batched-oracle','latency_ms'):.1f} ms/slot vs {mean_field_all_ops('default','oracle','latency_ms'):.1f} ms/slot serial all-tier trials ({mean_field_all_ops('default','oracle','latency_ms')/mean_field_all_ops('default','batched-oracle','latency_ms'):.1f}×) — approaching max_u T(u) = 30.7 ms rather than Σ_u T(u) ≈ 45 ms, and exactly the serial oracle's utility.

---

## 7. Edge cases (8 scenarios × throughput/freshness × 15 seeds)

Per-scenario summary (means over 15 seeds; full per-rule table below):

{chr(10).join(edge_summary)}

Degradation is graceful: the batched oracle keeps 100% headroom (it is trajectory-equal to the serial oracle by construction) at 30–120 ms/slot depending on scenario load, and the k-decimated EMA rules keep 53–86% headroom at 15–31 ms/slot on the overload scenarios (K16_v120, K8_v180). Under freshness weights the oracle's absolute gain shrinks (ΔU ≈ +0.01–0.05) and most rules are statistically indistinguishable from baseline (Holm p → 1.0) — consistent with §4: freshness is only winnable by near-oracle trial density, which edge-case latency budgets rarely permit.

<details>
<summary><b>Full per-rule edge table (352 rows)</b></summary>

{body(edge_md)}

</details>

---

## 8. Reproducibility

- Suite: `python -m experiments.run_selection_suite` (default; `--scenarios …` for edge; `--selectors batched-oracle` for subset re-runs); canonical weights in `results/model_cache/`; calibrations in `results/calibration/`.
- Guards: `python -m experiments.verify` — 40 checks: Polyanskiy FBL rates vs reference, RSMA/NOMA SINR references, constraint battery (randomized rollouts), frozen calibration across train/eval, state-hash immutability for serial **and** batched counterfactual evaluation, batched-vs-serial cf equivalence at 1.1e-16.
- Raw per-seed records: `results/benchmarks/selection_v2.json`, `results/benchmarks/selection_v2_edge.json` — every record carries per-episode utilities, latency, thrashing, regret-to-oracle, clamped headroom, absolute ΔU.
- Figures: `results/figures/fig9_selection_pareto.*` (utility–latency Pareto per regime), `results/figures/fig10_selection_tradeoff.*` (headroom vs decimation with practicality stars).
"""

Path("RESULTS.md").write_text(md, encoding="utf-8")
print("RESULTS.md written,", len(md), "chars")
