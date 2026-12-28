# Embodied Active Sensing — Tiered Hybrid Coordination (IoTJ Special Issue paper)

Target: **IEEE Internet of Things Journal**, Special Issue *"Embodied Active Sensing and Environment-Aware IoT Systems in 6G"* — deadline **January 31, 2027**.

**Claim (primary, CFP Layer 3):** one consistent, fresh, and trustworthy electromagnetic world model under adversarial agents, via a tiered hybrid — hierarchy as the planning backbone, trust-weighted physics-checked Dempster–Shafer voting as the arbiter, escalation by vote margin, physics-as-arbiter veto as the non-standard mechanism, gossip mode for partitions.

## Layout

```
config.yaml            every assumption, exposed and marked
sim/
  fusion.py            discounted DS fusion (conjunctive, open-world), physics veto, quorum gates
  trust.py             reputation EMA, freshness weighting, fingerprint-class Sybil cap
  common.py            fleet generation, Byzantine weight injection
  verify.py            unit checks + Theorem-1 safety property battery
  experiments/
    run_robustness.py  Byzantine-weight sweep x {flat, FedAvg-style, weighted-no-veto, ours, ours-weak}
    run_overhead.py    message/energy overhead vs flat voting + scalability sweep
    run_consistency.py belief convergence + world-model AoI
    run_benchmark.py   unified Task-4 benchmark: 5 metrics x 5 baselines x 4 scenarios
sim/build_benchmark_md.py  regenerates RESULTS_BENCHMARK.md from results/benchmark.json
results/               JSON outputs of the experiments (committed)
paper/main.tex         IEEEtran two-column manuscript (submission source)
paper/preview.pdf      rendered preview (reportlab; tex is the source of truth)
```

## Run

```bash
cd embodied-sensing
python -m sim.verify                     # property battery
python -m sim.experiments.run_robustness # ~60 s
python -m sim.experiments.run_overhead   # instant
python -m sim.experiments.run_consistency
python paper/build_preview.py            # renders paper/preview.pdf
```

## Current headline results (15 seeds, committed in results/)

| Claim | Result |
|---|---|
| Byzantine safety (Thm. 1) | 0% false acceptance at 40% Byzantine **weight** (flat voting: 37%; FedAvg-style: 0→100% plurality cliff; weighted-no-veto: 18%) |
| Weak-prior bound probe | with p_detect = 0.6, FA ≤ 2.1% — an order of magnitude below no-veto, consistent with the exp(−2W(·)²) bound |
| Overhead (Thm. 3) | 410–431 vs 4096 messages/slot (≈0.10×); fleet energy 0.030 J vs 0.29 J per slot (9.7×) — coordination energy counted |
| Consistency (Thm. 2) | belief error 4.7% at 40 rounds; world-model AoI 1.0 slot (steady state) |
| **Unified benchmark (Task 4)** | all 5 metrics × 5 baselines × 4 scenarios, ground-truth EM map (`RESULTS_BENCHMARK.md`): **ours is the only method recovering from persistent β = 0.4 (≈6 rounds)**; accuracy 0.82 vs 0.65/0.25/0.48 (FedAvg/flat/hierarchy); see manuscript Table II |
| **Learned Qwen manager** | Qwen3-0.6B QLoRA distilled from the handcrafted rule on 152,880 traces: **99.99% held-out agreement** (n = 25,600); closed loop matches handcrafted accuracy/recovery in all scenarios while cutting mean latency 2.2–3.6× (1.0–1.1 ms vs 2.3–3.9 ms); adapter + eval: `results/qwen_manager_lora/` (server), `results/manager_eval.json` |

## Status / roadmap

- [x] System model, threat model, architecture, Algorithm 1
- [x] Theorems 1–3 + corollary (safety, consistency, overhead) with proofs
- [x] Simulator + 3 experiments + property battery (5/5 checks)
- [x] IEEEtran manuscript draft (`paper/main.tex`) with real numbers
- [ ] Ray-tracing EM prior (validated solver) replacing the stochastic stand-in — *hypothesis with falsification test, Sec. VII*
- [ ] Continuous-field (quantized-cell) experiments
- [x] Unified benchmark (Task 4): 5 metrics × 5 baselines × 4 scenarios on a ground-truth EM map
- [x] Learned manager: Qwen3-0.6B QLoRA distilled from the coordination rule (99.99% agreement, closed-loop latency 2.2–3.6× lower)
- [ ] Gossip partition-mode simulation
- [ ] Full reference list
