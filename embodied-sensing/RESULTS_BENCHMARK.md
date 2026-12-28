# Benchmark — Task-4 metrics × all baselines (ground-truth EM map, 15 seeds, 95% CI in benchmark.json)

Setup: 8×8 EM map (spatially correlated LoS/blocked), 64 agents with 4×4 vantages (~16 voters/cell), 40 rounds with blockage waves (2%/round flip + contagion), persistent Byzantine agent set injected at round 10, correlated-fault scenario flips one fingerprint class (1/8 of fleet) persistently. Latency paths: reflex 0.05 ms (never votes), Tier-1 1.0 ms, Tier-2 escalation 20 ms — never mixed. Coordination (message TX/RX) energy is counted for every method.

## Clean (no adversary)

| Method | Fusion acc. | Accept rate | World-model AoI (slots) | Energy/hyp. (µJ) | Latency (ms) | Recovery (rounds) |
|---|---|---|---|---|---|---|
| Pure hierarchy (fiat) | 0.849 | 1.00 | 1.10 | 1040 | 1.00 | 40.0 |
| Flat unweighted voting | 0.966 | 0.98 | 1.10 | 2138 | 1.00 | 40.0 |
| FedAvg-style averaging | 0.981 | 1.00 | 1.10 | 2087 | 1.00 | 40.0 |
| Centralized oracle | 0.997 | 1.00 | 1.10 | 0 | 0.05 | 40.0 |
| **Ours (physics-arbitrated)** | 0.930 | 0.93 | 1.24 | 2272 | 2.26 | 40.0 |
| **Ours + Qwen manager (distilled)** | 0.923 | 0.93 | 1.10 | 2252 | 1.03 | 40.0 |

## Byzantine weight β = 0.2 (persistent, from round 10)

| Method | Fusion acc. | Accept rate | World-model AoI (slots) | Energy/hyp. (µJ) | Latency (ms) | Recovery (rounds) |
|---|---|---|---|---|---|---|
| Pure hierarchy (fiat) | 0.624 | 1.00 | 1.10 | 1040 | 1.00 | 38.2 |
| Flat unweighted voting | 0.761 | 0.83 | 1.29 | 2518 | 1.00 | 28.8 |
| FedAvg-style averaging | 0.933 | 1.00 | 1.10 | 2087 | 1.00 | 1.0 |
| Centralized oracle | 0.997 | 1.00 | 1.10 | 0 | 0.05 | 1.0 |
| **Ours (physics-arbitrated)** | 0.892 | 0.90 | 1.28 | 2368 | 2.84 | 1.4 |
| **Ours + Qwen manager (distilled)** | 0.888 | 0.90 | 1.11 | 2315 | 1.07 | 1.2 |

## Byzantine weight β = 0.4 (persistent, from round 10)

| Method | Fusion acc. | Accept rate | World-model AoI (slots) | Energy/hyp. (µJ) | Latency (ms) | Recovery (rounds) |
|---|---|---|---|---|---|---|
| Pure hierarchy (fiat) | 0.483 | 1.00 | 1.10 | 1040 | 1.00 | 40.0 |
| Flat unweighted voting | 0.253 | 0.51 | 3.28 | 4111 | 1.00 | 40.0 |
| FedAvg-style averaging | 0.651 | 1.00 | 1.10 | 2087 | 1.00 | 37.6 |
| Centralized oracle | 0.997 | 1.00 | 1.10 | 0 | 0.05 | 1.0 |
| **Ours (physics-arbitrated)** | 0.816 | 0.85 | 1.41 | 2556 | 3.89 | 5.9 |
| **Ours + Qwen manager (distilled)** | 0.826 | 0.85 | 1.11 | 2445 | 1.08 | 5.9 |

## Correlated fault (one fingerprint class flips, 12.5% of fleet)

| Method | Fusion acc. | Accept rate | World-model AoI (slots) | Energy/hyp. (µJ) | Latency (ms) | Recovery (rounds) |
|---|---|---|---|---|---|---|
| Pure hierarchy (fiat) | 0.581 | 1.00 | 1.10 | 1040 | 1.00 | 40.0 |
| Flat unweighted voting | 0.889 | 0.92 | 1.17 | 2270 | 1.00 | 1.6 |
| FedAvg-style averaging | 0.964 | 1.00 | 1.10 | 2087 | 1.00 | 1.0 |
| Centralized oracle | 0.997 | 1.00 | 1.10 | 0 | 0.05 | 1.0 |
| **Ours (physics-arbitrated)** | 0.906 | 0.92 | 1.27 | 2327 | 2.60 | 1.0 |
| **Ours + Qwen manager (distilled)** | 0.902 | 0.91 | 1.10 | 2291 | 1.04 | 1.7 |

## Reading

- **Fusion accuracy** counts abstentions as stale (the model keeps its previous value) — a safe abstention
  costs accuracy in the short run but never poisons the model; accept rate shows how much each method abstains.
- **Recovery (rounds)** = rounds from injection until accuracy ≥ 0.85; 40 = never recovered within the window.
  Only the reputation-purging protocol (ours) recovers from a persistent β = 0.4 adversary (≈6 rounds);
  hierarchy never recovers (fiat blindness), flat voting stalls at 51% accept rate with 3.3-slot staleness.
- At β = 0.4 ours holds 81.6% accuracy vs 65.1% (FedAvg), 25.3% (flat), 48.3% (hierarchy). At β = 0.2
  FedAvg's continuous average is unbeaten on raw accuracy but has **no safety gate**: it accepts at 100% and
  its accuracy is attack-bounded rather than gate-bounded — ours trades 4 points of accuracy for a
  veto-backed guarantee (Thm. 1) plus the only non-trivial recovery dynamic in the suite.
- Energy per accepted hypothesis is 2× hierarchy's because hierarchy decides on one vantage (16 msgs) —
  that cheapness is exactly its 48–58% accuracy under attack. Ours stays within 10% of flat voting's energy.
