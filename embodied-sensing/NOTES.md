# Self-critique log (quality bar: reject the first draft once)

## Draft 1 — rejected for the following defects

1. **Hidden centralization.** The coordinator both tallied votes *and* applied the physics
   veto. A compromised coordinator could censor minority reports while claiming they were
   vetoed. → Fixed: vetoes are computed locally by each voter against its own physics
   check; votes are signed; the coordinator tallies but cannot forge or veto. Gossip
   fallback covers coordinator censorship.
2. **Correlated-error blind spot.** Reputation weighting alone treats 100 colluding clones
   as 100 independent sensors when they share one vantage/failure mode. → Fixed:
   channel-fingerprint classes with a weight cap (κ=0.25); physics prior decorrelates
   (shared physics, unshared failures).
3. **Unaccounted coordination energy.** First overhead table quoted probe energy only.
   → Fixed: message TX/RX energy counted for every protocol including baselines
   (Sec. VI-B); 0.29 J vs 0.030 J fleet-wide per slot with both sides counted.
4. **Mixed latency paths.** Early text quoted "sub-ms decisions" while the deliberative
   path costs 1–20 ms. → Fixed: reflex (0.05 ms, never votes) and deliberative
   (Tier-1 1 ms, Tier-2 20 ms) paths are reported separately everywhere.

## Residual risks (flagged in Sec. VII of the paper)

- The EM prior is a stochastic stand-in (p_detect=0.95), not a validated ray-tracing
  model; Thm. 1's bound is parameterized by (p_d, p_a) so it transfers, but the absolute
  FA numbers will move with the real prior. Falsification test in Sec. VII.
- Closed discrete hypothesis space; continuous fields via quantization (lossy, cell-size
  sweep required).
- Veto independence (Assm. 1) fails under a physics-prior exploit; prior compromise is
  out of scope, twin-signed prior updates recommended.
- FedAvg-style baseline shows a plurality cliff, which is a property of plurality
  decisions without a quorum gate — reported as a baseline artifact, not over-claimed.
