# HANDOFF — Embodied Active Sensing + AXIS-WAVE (IEEE IoTJ Special Issue)

**Captured:** 2026-12-31 · **Working folder:** `C:\Users\ROG\Desktop\paper ieee`
**Purpose:** resume in a fresh terminal without re-deriving state. Sections 1-6 are the
canonical project record (verbatim from what we established); 7-8 are this session's delta.

---

## 1. PROJECT
IEEE IoTJ Special Issue **"Embodied Active Sensing and Environment-Aware IoT Systems in
6G"**. Submission deadline **Jan 31 2027** (31 days from 2026-12-31). Submission portal:
`ieee.atyponrex.com/journal/iot` (select the Special Issue at "Article Type").

## 2. CORE CLAIM
Tiered hybrid — **hierarchy plans, quorum-gated physics-checked Dempster-Shafer voting
arbitrates in-tier, vote-margin disagreements escalate, reflexes bypass voting.**
Physics-as-arbiter veto is the primary novel mechanism.

## 3. CANONICAL NUMBERS (do not change)
N=256, K=16, d=8, c=10, tau=0.6, phi=0.4, kappa=0.25, pd=0.95, pa=0.02, 152,880 training
traces, Qwen3-0.6B QLoRA 4-bit, 15 seeds. Headline: **82.6% accuracy at beta=0.4** (vs FedAvg
65.1%), **0/6000 false accept**, **0.10x messages**, **9.7x lower energy**, recovery ~6 rounds,
manager cuts latency **2.2-3.6x**.
> Note: 82.6% is the **Qwen-manager** closed-loop figure; the handcrafted core is 0.816 at
> beta=0.4 (both verified this session — see Sec. 8). Keep the two distinct.

## 4. STRESS-TEST FINDINGS STILL OPEN
- **F2** liveness collapse at beta=0.5 (mass gate binds, accept rate -> 0); reframe as a
  boundary, not a win.
- **F4** recovery metric ill-posed; claim the **PURGE CURVE**, not rounds-to-threshold.
- **F5** Thm.1 numerically vacuous at W=1; state both clauses + a bound-vs-sim plot.
- **F7** manager agreement is in-distribution only; label it, add OOD.
- **F1 / F8** statistical hygiene.

## 5. EXPERIMENT BACKLOG E1-E8
E1 denominators + CP bounds · E2 beta sweep 0.30-0.55 liveness curve · E3 weak-prior below
limit · E4 purge curves · E5 Thm1 bound plot · E6 OOD manager · E7 30+ seeds at beta=0.2 ·
E8 cross-class Sybil.

## 6. SUPERVISOR PRIORITIES
- **P0** reconcile logs/denominators + re-derive Thm.1 + beta sweep.
- **P1** corrupt prior + OOD + robust-aggregation baselines (Krum, Multi-Krum, trimmed mean,
  FLTrust).
- **P2** UAV mobility + RF/network integration.

## 7. ARTIFACTS ALREADY BUILT (in this folder)
- **`Embodied_Active_Sensing_AWHS_Unified_Manuscript.pdf`** — 5 pages, 487 KB, registered as
  Artifact. All verified tables + 7 figures + verification ledger. **This is the submission
  draft.**
- `Embodied_Active_Sensing_Verified_Manuscript.pdf` — core-paper reference (standalone).
- `AXIS_WAVE_AWHS_Manuscript.pdf` — extension-appendix reference (standalone).
- `Embodied_Active_Sensing.pdf` — original draft (the problem statement being solved).
- `EXPERIMENTS_VERIFICATION_REPORT.md` — server rerun report (core claims vs actuals).
- `PROGRESS_REPORT.md` — project progress snapshot.
- `axis_wave/` — AWHS battery artifacts: `AXIS_WAVE_RESULTS.md`, `v0-v6.json`, `figs/*.png`.
- `build_*.py`, `make_figures.py` — reportlab/matplotlib generators (edit a number, rerun).

## 8. WHERE WE LEFT OFF
**Done this session (all re-executed on the school HPC node, CPU-only, bit-for-bit vs the
committed artifacts):**
- Verified the core paper: `sim.verify` 5/5; robustness/overhead/consistency reproduced;
  **regenerated the missing `benchmark.json`** (Table VI reproduced exactly).
- Built the **AXIS-WAVE (AWHS) extension** end-to-end: `sim/axis_wave/{cluster,wave,
  fusion_axis,run_axis_wave,charts_axis,build_report}.py` + V0-V6 battery + report.
- Merged core + extension into the **Unified Manuscript** (Sec. 7).

**Two structural findings the extension produced (now in the ledger, need action):**
1. **BLOCKING — fusion operator is NOT associative.** The repo's `combine_conjunctive` routes
   conflict mass to `Theta` (full frame), which revives on later same-claim votes, so
   hierarchical fusion != flat fusion. Minimal repro + counterexample in `axis_wave/v1.json`.
   **Next task A (do first):** implement a **dead-sink conflict fusion** as an *additive*
   function (do NOT modify `sim/fusion.py`), re-run V1 to green, then re-run V2/V3 under the
   corrected operator.
2. **Line cap is exploitable** under whole-line capture (FA 0.262 at beta=0.4 vs 0.000 scatter).
   **Next task B:** line-quorum cap (bound the *number* of lines at the kappa ceiling), re-test.

**Also open / candidate next tasks:**
- **FedDRL-RSMA reconstruction manuscript** — the third project piece, not yet written. Build
  from the **canonical** `results/tables/table6_astar_comparison.md` (A* 0.386 +/- 0.069) and
  `results/summary/summary.json`, NOT the stale README numbers (0.465 +/- 0.171 still in
  `README.md` Sec.3 / `REPORT_Astar_Qstar.md` Sec.8 — flagged, unfixed).
- **E2 liveness-curve experiment** (backlog) — beta sweep 0.30-0.55, directly addresses F2.
- **E8 / stress battery** — `stress_battery.py` + `STRESS_RESULTS.md` are **absent** on the
  server and **not on the `embodied-active-sensing` branch**; the `stress-battery` branch was
  never confirmed pushed to origin. AWHS V3 did NOT reproduce the E8 cap-inversion (worst FA
  0.0085 at pd<=0.8) — unreproduced-here, not refuted.

**Environment / how to resume:**
- Server: `ssh -p 2225 houssam@10.13.0.201` (**key auth works, no password needed**). Host
  `68f5c03047bf`, 144 cores / 251 GB RAM. Repo copy `~/embodied_sensing` (NOT a git checkout;
  no `git`/`curl`/`ping` in the default shell; `wget` only). Python 3.10.12, numpy 2.2.6,
  scipy 1.15.3, torch 2.7.1+cu126.
- GitHub is **unreachable from both the laptop (443 timeout) and the server (no git)** — verify
  origin branch state from a machine with egress before assuming `stress-battery` exists.
- Local authoritative mirror of the branch: `C:\Users\ROG\Desktop\experiements` (git repo,
  HEAD `90a1de8` == `origin/embodied-active-sensing`, 1538 files).
- Rebuild PDFs: `py make_figures.py` then `py build_unified_manuscript.py` (from this folder).
- Re-run AWHS: `cd ~/embodied_sensing && python3 -m sim.axis_wave.run_axis_wave` then
  `python3 -m sim.axis_wave.charts_axis && python3 -m sim.axis_wave.build_report`.

---
*Numbers in this file trace to: `axis_wave/v*.json` (AWHS, sha256 in AXIS_WAVE_RESULTS.md
appendix) and the 2026-12-31 server rerun of `sim/experiments/run_*.py` (core).*
