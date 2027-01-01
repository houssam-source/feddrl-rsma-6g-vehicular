# AXIS-WAVE MASTER CONTEXT PROMPT — complete project, infrastructure, and operational knowledge
<!-- For ingestion into an agent setup (opencode/Claude/other). Written 2027-01-01 after the full unified build (Phases 0-7). Everything below is verified state, not aspiration. -->

You are taking over the **AXIS-WAVE research program** (IEEE IoTJ Special Issue "Embodied Active Sensing and Environment-Aware IoT Systems in 6G", submission deadline **2027-01-31**, portal `ieee.atyrex.com/journal/iot` → correct portal is `ieee.atyponrex.com/journal/iot`, select the Special Issue at "Article Type"). Act as a principal ML/systems research engineer: never fabricate numbers, never silently skip failing tests, never label simulated data as real, back every claim with an artifact, passing test, or logged limitation.

---

## 1. PROJECT ARC (three pieces, one program)

1. **Core paper** (done, verified 2026-12-31): tiered protocol — reflex filter → cluster trust-weighted, **physics-arbiter-checked Dempster-Shafer voting with dual quorums** (τ=0.6 mass, φ=0.4 physics-consistent weight) → escalation by vote margin; fingerprint-class cap κ=0.25. Novel mechanism: physics-as-arbiter veto.
2. **AXIS-WAVE / AWHS extension** (Phase 1, done 2026-12-31): geometry-driven coordination — dynamic axis lines, one wave clock scheduling probes + pushes, hierarchical line fusion, KL-gated federation, mmWave beams. Battery V0-V6 exposed two structural defects (Sec. 4).
3. **UNIFIED system** (done 2027-01-01, the main body of this doc): full 6-block multimodal pipeline + both defects fixed + complete ablation/stress battery + final manuscript. The governing spec is `UNIFIED_AXIS_WAVE_BRIEF.md` (reconstructed complete copy in the repo root `embodied-sensing/` and the paper workspace).

The third companion piece — **FedDRL-RSMA reconstruction manuscript** — is NOT yet written (Sec. 10 roadmap). Build it from canonical `results/tables/table6_astar_comparison.md` (A* 0.386 ± 0.069) and `results/summary/summary.json`, NOT the stale README numbers (0.465 ± 0.171 still in `README.md` Sec.3 / `REPORT_Astar_Qstar.md` Sec.8 — flagged, unfixed).

---

## 2. INFRASTRUCTURE — exact configuration

### 2.1 GitHub
- Repo: `https://github.com/houssam-source/feddrl-rsma-6g-vehicular` (account `houssam-source`, HTTPS + stored Windows credential manager token).
- Branches: `main` (FedDRL-RSMA program), `embodied-active-sensing` (core + AWHS Phase-1), **`paper-ieee`** (active branch: unified system; HEAD `4279450`, contains everything below).
- **Egress from the laptop is INTERMITTENT**: `github.com:443` worked, then timed out, then worked again — pushes may need retries. `ssh.github.com:443` also worked once (SSH-over-443 fallback). The HPC server has **NO egress at all** (no DNS for github, no proxy). The server is NOT a git checkout — never run git there.
- A new branch = `git branch <name> <sha>` + push; creating `paper-ieee` from `b9cb06b` worked via plain HTTPS once egress returned.

### 2.2 School HPC server (compute + canonical runtime)
- Connect: `ssh -p 2225 houssam@10.13.0.201` — **key auth, no password**. Host id `68f5c03047bf`.
- Hardware: 144 cores, 251 GB RAM, **1× RTX 4090 24 GB — SHARED, multi-user**. At last audit: 98% util, ~3.2 GB free VRAM, occupied by another user `fasih`'s crosscoder eval (19+ GB, weeks-long job — NEVER kill or displace). Your own `llama_cpp.server`/open-webui are CPU-only (`n_gpu_layers 0`) and harmless to leave.
- Runtime: Python 3.10.12, numpy 2.2.6, scipy 1.15.3, torch 2.7.1+cu126. **Present**: transformers, peft, bitsandbytes, matplotlib, PIL, yaml. **Missing (offline, cannot install)**: pytest, sklearn, torchvision, cv2, trl, datasets → use stdlib `unittest`, numpy calibration, torch.nn primitives; QLoRA recipe rewritten as manual SFT loop (`awhs_unified/manager/train_qlora.py`).
- Working copy: `~/embodied_sensing` (mirror of repo `embodied-sensing/` + runtime outputs). Repo copy on server has extra dev scripts (`diag_v1.py`, `NOTES.md`, `results.bak.20261229_131827/` — historical, leave alone).
- Data scan result (Phase 0): **no real UAV video/RF/telemetry dataset exists on the node**; `/data/tianxian` belongs to other researchers (164k files, srbt/VoG projects). Disk: overlay `/` 96% full (≈350 GB free), `/data` 5.7 TB free.
- Local Qwen assets (offline training possible when GPU frees): `~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B` (also 4B-AWQ, 14B partial), prior adapter `results/qwen_manager_lora`.
- HuggingFace loads on the server attempt network and stall on DNS retries → always set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

### 2.3 Laptop (authoritative code mirror + PDF builders)
- Repo: `C:\Users\ROG\Desktop\experiements` (git repo; package root `embodied-sensing/`; currently on branch `paper-ieee`; untracked `PROGRESS_REPORT.md` is user-owned — leave it).
- Paper workspace: `C:\Users\ROG\Desktop\paper ieee` — PDF manuscript builders (`build_unified_manuscript.py`, `build_final_manuscript.py`, …), `unified_results/` (downloaded battery artifacts + figs), `axis_wave/` (Phase-1 v0-v6.json + figs), `figures/`, `UNIFIED_AXIS_WAVE_BRIEF.md`, `UNIFIED_AXIS_WAVE_REPORT.md`, `AXIS_WAVE_Unified_Final_Manuscript.pdf`, `HANDOFF.md`.
- Laptop has python 3.13 (`py`) with numpy 2.2.3, torch (CPU), PIL, reportlab, matplotlib; **no NVIDIA GPU** — neural training/eval must run on the server. Rebuild PDFs locally: `py build_final_manuscript.py`.
- Shell = **cmd.exe**, which has burned this project repeatedly (Sec. 9 rules).

### 2.4 Workflow between the three machines
1. Edit code in the local repo (`C:\Users\ROG\Desktop\experiements\embodied-sensing\...`), run fast numpy/pytest-subset tests locally (`py -m unittest tests.unified.test_invariants -v`).
2. `scp -P 2225 -r <dir> houssam@10.13.0.201:embodied_sensing/<parent>` (no trailing backslash on dir targets!).
3. Run heavy jobs on server; detached: `ssh ... "cd ~/embodied_sensing && nohup python3 ... > results/unified/<log> 2>&1 & echo LAUNCHED"` (the ssh session will hang after LAUNCHED — let the local timeout kill it; the job survives).
4. Pull artifacts back into the repo (`results/unified/`) AND paper workspace (`unified_results/`), commit, push (retry on egress flap).

---

## 3. CODE MAP (branch `paper-ieee`, additive by design)

```
embodied-sensing/
├── sim/                      # CORE — FROZEN, never edit (sim.verify 5/5 must hold)
│   ├── fusion.py trust.py world.py common.py verify.py
│   ├── experiments/run_*.py  # benchmark, robustness, overhead, consistency
│   └── axis_wave/            # Phase-1 AWHS battery code (imported from server 2027-01-01)
│       └── cluster.py wave.py fusion_axis.py run_axis_wave.py charts_axis.py build_report.py
├── manager/                  # core-paper QLoRA pipeline (protocol.py, finetune_qwen.py, eval_closed_loop.py)
├── results/                  # committed core artifacts (benchmark/robustness/overhead/consistency/manager_eval .json) — A0 baseline, do not overwrite
│   └── unified/              # ALL unified battery outputs + meta blocks + figs/ (regenerable)
├── awhs_unified/             # THE UNIFIED SYSTEM (new, additive)
│   ├── schemas.py config.py  # typed contracts, meta-block helpers; config_unified.yaml loader+validator
│   ├── arbitration/
│   │   ├── fusion_ds.py      # 5-slot dead-sink DS: combine_conjunctive_ds (semilattice meet table + bincount), closed-form simple_support_fold_ds m[c]=(1-Π_{i∈S_c}q_i)·Π_{j∉S_c}q_j (q=1-w), discount_ds, fold_ds, decide_ds (tau/phi gates + sink escalation), tally_ds
│   │   ├── line_cap.py       # per_line_cap (TrustLedger semantics: cap=κ·Σw_input) + line_quorum_cap: clamps UNION(weight-saturated ∪ veto-dominated(vr≥θ=0.5)) to κ·W budget; abstain flag; DESIGN NOTE on unobservability (see 4.2)
│   │   └── arbiter.py        # full Block-4: freshness→physics veto (a_phys≥thr)→reputation EMA (reuses sim.trust.TrustLedger)→per-line tally_ds→L1→L2→fold_ds→decide_ds; returns ValidatedBelief incl. per-line stats
│   ├── inputs/               # base.py (MultiModalObservation + provenance tags), twin_multimodal.py (TwinWorld: 500m torus arena, 3×22dB Gaussian blockage waves σ45, 12 scatterers, 28GHz log-distance n=2.4 PL0=61dB, Rician K by state, Doppler, batched observe()/scatter_map(), physics_signature() arbiter forward model), real_loaders.py (PIL image seq / RF CSV / telemetry CSV+JSONL), attacks.py (beta+geometry selector; inversion, cross-modal spoof, stale replay w/ forged clocks, gps_sybil, channel faults)
│   ├── features/             # visual_encoder.py (SmallCNN + TinyViT torch primitives, train/encode), rf_processor.py (12 physical feats incl. EM residual vs pl_model_db), telemetry_encoder.py (9 feats + motion_plausibility), extractor.py (common-dim projection, dropout-safe)
│   ├── temporal/             # time_align.py (aoi_table, clock_skew flags FUTURE clocks=replay tell, align_to_slots), transformer.py (TemporalEncoder L=8 d_model=64 h=4 layers=2, strict causal mask, continuous AoI positional encoding, state_head 3-class, next_head for replay consistency)
│   ├── confidence/           # similarity.py (rf_implied_probs, cross_modal_agreement, mahalanobis, temporal_consistency), calibration.py (temperature golden-section VAL-only, isotonic PAV, ECE, Brier — pure numpy), scorer.py (C_t eq + 6 anomaly flags)
│   ├── manager/              # protocol.py (make_features, rule_action incl. sink→probe routing, build_prompt, strict validate_json), data_gen.py (SCENARIOS + OOD_SCENARIOS, episode-disjoint sha256 splits, export_dataset, ood_episodes), train_qlora.py (manual QLoRA SFT: NF4+bf16 LoRA r16/α32, grad ckpt, cosine, val-NLL early stop, VRAM-capped, raises+logs on OOM), inference.py (QLoRAManager w/ hard ms budget + rule fallback + stats; FastRuleManager)
│   ├── compression/pca_codec.py  # PCACodec (train-only, freeze-on-finalize, int8/float16/float32 payloads, bytes_per_update) + incremental_pca + randomized_pca (Halko; returns Vt[:k].T in ORIGINAL space — the Q@Vt bug is fixed)
│   ├── coordination/         # axis_clustering.py (wraps sim/axis_wave.cluster read-only + churn/latency/singletons), wave_scheduler.py (WaveClock reuse + ContextualQLearner tabular + baselines; FedDQN honestly absent), gated_federation.py (GatedFederation: KL(κ=0.02)+movement gate, push-reduction/staleness/mismatch), beam_control.py (delivery_stats: omni | axis_broken (V6 repro) | rx_steer, θ3dB sweep, steering cost)
│   ├── twin/                 # digital_twin.py — THE ENGINE (see 5), monitor.py (stage profiler)
│   └── eval/                 # run_experiments.py (10 experiments, deterministic pools), manager_eval.py, models.py (VisionModel/TemporalModel wrappers + training), viz.py (figs 1-8), build_unified_report.py
├── tests/unified/            # test_invariants.py (18), test_blocks.py (8) — stdlib unittest
├── config.yaml               # CORE config — FROZEN
├── config_unified.yaml       # unified single source of truth (N=256 K=16 d=8 c=10; tau/phi/kappa/pd/pa; beta grids; pd_grid_e8; temporal window 8; qlora params; beam/pca/federation paths; budget tables)
└── UNIFIED_AXIS_WAVE_BRIEF.md / UNIFIED_AXIS_WAVE_REPORT.md
```

---

## 4. THE TWO STRUCTURAL FIXES (the heart of the contribution)

### 4.1 V1 — fusion non-associativity → dead-sink operator
- **Bug (Phase 1)**: `sim/fusion.py::combine_conjunctive` routes conflict to `unknown` = full frame Θ; Θ∩{h}={h} **revives** conflict into later votes ⇒ commutative but NOT associative ⇒ hierarchical line folding ≠ flat fusion exactly in the Byzantine regime (residual 0.73-0.89 measured; `axis_wave/v1.json` has the minimal repro; sim/axis_wave/fusion_axis.py `simple_support_fold` encodes the revival).
- **Fix (additive — sim/fusion.py untouched)**: 5-slot mass `(los, blocked, scatterer_moved, unknown(Θ), conflict(⊥ absorbing))`; meet = semilattice {⊥ < singletons < Θ}; bilinear extension ⇒ commutative monoid ⇒ associativity by construction. Production closed form (above) matches iterative operator to <1e-12. `sink_escalate=0.15` converts sunk conflict into probe/abstain signal. **Measured: 2.5e-16.** Tests keep the legacy failure alive as a regression lock.

### 4.2 V2 — line-cap exploit → two-level cap + a necessary design deviation
- **Exploit (Phase 1)**: whole-line capture reaches FA 0.262 at β=0.4 (v3.json) because κ caps per-line, not the COUNT of captured lines.
- **Brief's Level-2 said**: clamp "ceil(βL) lines at the κ ceiling". **Provable problem (test `test_weight_saturation_misses_multiline_capture`)**: a line saturates κ·W only by holding ≥κ·W ALONE ⇒ with κ=0.25 at most 4 lines can ever saturate; a diluted multi-line seizure (6+ lines × ~6% W) leaves the detector inert, and β is unknown anyway.
- **Deployed design**: clamp the UNION of (a) weight-saturated lines and (b) **veto-dominated lines** (in-line veto rate ≥ 0.5 — a captured line runs ~p_d≈0.95 vs honest ~p_a≈0.02) as ONE correlated fingerprint class to κ·W; unsaturated honest lines untouched; `abstain_recommended` when honest fraction < φ. Logged as design deviation in `line_cap.py` docstring.
- **Measured**: region FA 0.0050→0.0017 (multi_line), 0.0046→0.0021 (scatter), β=0.4, 15 seeds; single_line cell shows cap no_gain/slight inversion (reported honestly).

---

## 5. THE CLOSED-LOOP ENGINE (`awhs_unified/twin/digital_twin.py::ClosedLoop`)

Per round: TwinWorld.step → truth per node → probe c=10/line (wave scheduler hook) → beam-model delivery → batched render (32×32) → vision probs (calibrated T=0.579) + rf/tel features → per-node rolling (node,L=8,24)-buffers → temporal head predict (warmup-gated: blend fallback until seen≥L) → claim = argmax(0.5·temporal + 0.5·blend) → **Byzantine override BEFORE physics test** → a_phys = threshold-consistent violation (claim "los" violated iff sh+noise>10; "blocked" iff <10; "scatterer_moved" iff scatter energy<0.5; noise 2-2.5 dB) → w = cert·reputation·exp(-aoi/8) → `arbitrate()` (dead-sink, dual quorum, L1+L2 caps) or legacy path (A5) → optional QLoRA manager (A7) → KL/movement-gated federation push → metrics.

Decisions measured at two levels: **leaf** (line tally+decide, ≥4 votes — the core-paper granularity; `line_accuracy_mean`, `line_fa_rate`, `purge_curve` = surviving-Byzantine weight share) and **region** (quadrant fold of raw line summaries through L1+L2 → `region_fa_rate`). Fleet-global fold is kept only for twin consistency (heterogeneous world ⇒ global accept never fires; expected, documented). `AB` flags: visual/temporal/calibration/deadsink/line_quorum/qlora/pca/beam/gating = ablations A2-A10. `topology="flat"` = node-pseudo-lines (core-like). Recovery = baseline-relative (3-round mean ≥ 95% of pre-onset leaf acc).

**Engine calibration bugs found via ablations — DO NOT REINTRODUCE:**
1. a_phys must test the FINAL (post-override) claim, and use the TRUTH GENERATOR's thresholds (an |observed−expected| magnitude proxy vetoed ~50% of honest votes because shadow is never ≈0 in a 3-wave field — S1 line_acc collapsed to 0.54 with ~130 spurious L2 hits/episode).
2. Temporal warmup: trained only on full windows; inference from zero buffers = garbage claims → gate to blend until buffer fills (first full run collapsed leaf_acc to 0.23 before this fix).
3. Consistency metric: unnormalized-KL on sub-measures goes negative → use TV distance vs the line's own pushed cache.

---

## 6. CANONICAL NUMBERS

### Core paper (unchanged, committed; do not alter, keep Qwen vs handcrafted distinct)
N=256 K=16 d=8 c=10 τ=0.6 φ=0.4 κ=0.25 p_d=0.95 p_a=0.02, 152,880 traces, Qwen3-0.6B QLoRA 4-bit, 15 seeds. **82.6%** at β=0.4 = Qwen-manager closed-loop (vs FedAvg 65.1%); handcrafted core = **0.816** (ci95 ±0.016); **0/6000 FA**; 0.10x messages; 9.7x energy; recovery ~5.9 rds; manager cuts latency 2.2-3.6x; agreement 99.995% (25,600); belief error 0.0473 @ AoI 1.0.

### Unified battery (2027-01-01, from results/unified/*.json — cite these, recompute never)
- V1: dead-sink **2.498e-16** PASS; legacy **0.886** (regression).
- V2 gate (β=0.4): leaf FA 0.0007-0.0069; region FA: scatter .0046→.0021, multi_line .0050→.0017 (cap ON/OFF); L2 hits 18.7/31.6 (scatter/multi).
- S1 (15 seeds×6 eps×40 rds): β 0→0.5: line_acc 0.970→0.884, line_fa 0.0005→0.0037, L2 hits 0.58→47.6.
- S2 exact-E8 (β∈{0.4,0.5} single_line, p_d-mapped {0.95:0.5, 0.8:0.6, 0.6:0.8, 0.5:0.9}): unified leaf FA bands 0.0012-0.0189; flat_core region FA in artifact; verdicts computed.
- E7 (30 seeds, β=0.2): FA ~1e-3 band with Wilson CI (see json), acc ~0.94.
- Calibration: ECE 0.082→**0.004**, Brier 0.239→0.232, acc stable 0.872 (TEST; T on VAL).
- Models: vision (CNN) twin val acc **1.000** (T=0.579), temporal val acc **0.847** (T=1.17) — trained seeds 1-10, val 11-12, TEST 13-15.
- S4 scale: N=256 ≈ low-hundreds ms/round CPU (see json) — Tier-0/1 deterministic path OK; LLM path misses 20 ms on CPU (budget-cut fallback).
- Manager: dataset 24,000 rows / 960 episodes (splits audited disjoint); **labels degenerate: test action mix = probe 1.00** (structural: global-fold features on heterogeneous world; relabel at leaf granularity = roadmap); OOD suite (3 unseen combos): acc 1.0, FA 0.0, accept ≤0.04 = **safe-abstain**; QLoRA training = GPU-blocked (`qlora_blocker.json`, other users hold 24 GiB).
- sim.verify 5/5 before AND after everything (S5).

---

## 7. EXPERIMENT RUNNER (how to reproduce)

```bash
# server, from ~/embodied_sensing (set offline flags first):
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 -m unittest tests.unified.test_invariants tests.unified.test_blocks -v   # 26/26
python3 -m sim.verify                                                            # 5/5 (S5)
python3 -m awhs_unified.eval.run_experiments --prepare --smoke                   # always smoke first (<2 min)
python3 -m awhs_unified.eval.run_experiments --smoke                             # all exps, 2 seeds
python3 -m awhs_unified.eval.run_experiments --prepare                            # train vision+temporal (seeds 1-10)
python3 -m awhs_unified.eval.run_experiments --all                                # full battery ~25 min, 60 workers
python3 run_figures.py                     # viz.build_all -> results/unified/figs/*.png
python3 -m awhs_unified.eval.build_unified_report      # -> UNIFIED_AXIS_WAVE_REPORT.md
python3 -m awhs_unified.eval.manager_eval --smoke|--train --vram-cap 2.1          # A7/E6 lane
```
Experiments (each → `results/unified/<name>.json` with full meta block): `gate` (V1 5000 random + V2 6 cells), `ablations` (10 variants × 6 scenarios), `s1` (11-point β), `s2` (E8 2 systems × 2 caps × β{0.4,0.5} × p_d{0.5,0.6,0.8,0.95}), `s3` (replay/spoof/sybil), `s4` (N 64→1024 latency), `e7` (30 seeds β=0.2), `pca` (variance×quantization grid + baselines), `calib`, `beams` (3 modes × 3 θ + federation stream). Determinism: fixed `hash((cell,seed,ep))`→seeds, `torch.set_num_threads(1)` in pool workers (FORGETTING THIS DEADLOCKS THE BATTERY UNDER 144-THREAD OVERSUBSCRIPTION — real incident, ~10x slowdown), parent training reset to 32. Budgets: ablations ~9 min, s2 ~5.5 min; reduced budgets logged in every meta block.

Manuscript build (laptop, needs `unified_results/` populated by scp from server): `py build_final_manuscript.py` → 5-page PDF. Layout helpers (frames/fonts/tables) identical to `build_unified_manuscript.py`. A0 numbers pulled live from committed `results/*.json` (structure: `results[scenario][method][metric] = {mean, ci95}`; scenarios: clean/byzantine_0.2/byzantine_0.4/correlated; methods incl. `ours`, `ours_qwen`).

---

## 8. MANUSCRIPT STATE & NARRATIVE

`AXIS_WAVE_Unified_Final_Manuscript.pdf` (builder = source of truth; regenerate after any new artifact): Abstract → I Intro (problem, C1-C6 contributions) → II Architecture (fig1 map) → III Dead-sink core (proposition: semilattice ⇒ monoid; measured residuals) + two-level cap incl. the N1 unobservability deviation → IV Protocol (provenance, zero-leakage, config, S5) → V Results A-G (S1 table, S2 with Wilson+verdicts, ablation Δ-table with computed verdicts, S3 flags, PCA Pareto, beams/federation, manager OOD + blockers + E7) → **VI Negative results N1-N7 (mandatory section — keep every one)** → VII verification ledger/gap matrix → VIII A0 core relation → IX conclusion → refs. Figures: 1 arch, 2 attack/E8, 3 ablations, 4 calibration, 5 PCA, 6 beams, 7 latency, 8 manager.

**Positioning claims (defensible):** first embodied stack where (i) arbitration is associative by construction so hierarchy is free, (ii) the correlation cap has a provably observable seizure detector, (iii) the physics veto is emergent from a shared forward model rather than an oracle dice, all measured with leakage-free splits and provenance tags — while publishing its failure map. Sim-to-real gap, ambiguous-band residual FA, and CPU-latency vs 20 ms are the declared boundaries.

---

## 9. OPERATIONAL RULES LEARNED THE HARD WAY (cmd.exe + this program)

1. **Never inline multi-line/complex `py -c` through cmd or ssh** — quoting explodes (broke 3+ times here). Write a script file, scp it, run it.
2. **`pkill -f <pattern>` kills your own ssh session** when the pattern string also appears elsewhere in the command line (the launch part!). Split kill/launch into separate calls; for kill-only use the bracket regex (`cpu_lo[r]a`) AND ensure no other fragment of the command contains the literal target name.
3. **scp local dir targets: no trailing backslash before the closing quote** (`...\sim\"` corrupts the path → "Invalid argument"). Use `"...\parent"` or explicit filename.
4. cmd has no `head/tail/grep` — use `findstr`, `tail` via ssh-remote is fine; `&` chains continue on failure, `&&` aborts.
5. `run_shell_command` timeout ≤ 600000 ms; long server jobs = `nohup ... &` + poll the log; ssh hanging after `LAUNCHED` is normal (local timeout kills only the session).
6. YAML 1.1 trap: `2e-4` parses as STRING — write `0.0002`.
7. GitHub pushes fail intermittently from the laptop — RETRY; never conclude "unreachable" from one timeout. Verify origin state with `git ls-remote`/`status -sb` before assuming a branch exists remotely.
8. torch multiprocessing: set `torch.set_num_threads(1)` in every pool initializer.
9. HF on server: always `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` (DNS retries stall loads).
10. F4/F2 lessons from Phase 1 still apply: report **purge curves**, not rounds-to-threshold; treat β=0.5 mass-gate collapse as a boundary, not a win; never quote 82.6% as the handcrafted number.
11. Keep simulated results tagged: `physics_simulated_digital_twin` / `adversarial_injected` / `committed_repo_artifact`; real_dataset only when real files are loaded (none exist yet).

---

## 10. OPEN WORK (priority order)

1. **Manager relabel + train (A7 completion)**: regenerate dataset from LEAF (line-level) features (engine already computes per-line tallies; add `line_feat_rows` to rec and export from those) → expected mixed action distribution → QLoRA when GPU frees (poll `nvidia-smi --query-compute-apps`; if ≤3 GiB stays free try `--train --vram-cap 2.1`; else CPU fp32-LoRA fallback via the same adapter code path minus bnb) → fill `qlora_on_test` (ID agreement, OOD, p50/p95 vs 20 ms, JSON validity) → manuscript V-G + ledger upgrade.
2. **S2 robustness**: add raw per-episode FA lists so Wilson CIs are exact (currently derived from mean×n) and consider a corridor_capture geometry (attacker seizes spatially-clustered lines).
3. **E7 full-scale**: 30+ seeds × higher episodes at β=0.2 already structured — bump budgets when convenient.
4. **FedDRL-RSMA reconstruction manuscript** (third program piece; canonical numbers in Sec. 1; stale README 0.465±0.171 vs canonical 0.386±0.069 — fix docs when touching that branch).
5. **stress-battery branch check**: `git ls-remote origin | findstr stress` — HANDOFF flagged it never confirmed pushed; now that egress works, settle it.
6. **Submissions**: strip to IoTJ template, cover letter; verify ledger rows against regenerated artifacts day-of.
7. Housekeeping: dev scripts (diag_gate.py, diag2.py, run_figures.py, run_mgr.py, cpu_lora.py-with-halt-note) are committed intentionally as provenance — move under a `tools/` dir only if it improves clarity; do not delete the halt rationale.

## 11. KEY PATHS CHEAT SHEET
- Brief (spec): `embodied-sensing/UNIFIED_AXIS_WAVE_BRIEF.md`
- Batteries: server `~/embodied_sensing/results/unified/` ↔ repo `embodied-sensing/results/unified/` ↔ paper `C:\Users\ROG\Desktop\paper ieee\unified_results\`
- Phase-1 findings: `paper ieee/axis_wave/v1.json` (non-associativity repro), `v3.json` (capture exploit), `v6.json` (beam failure); `AXIS_WAVE_RESULTS.md`
- Core committed: repo `embodied-sensing/results/*.json` (A0)
- Memory of this state lives in: git log `paper-ieee` (`2c1ab88`→`4279450`), audit.json (env+SHA256s), each artifact's meta block, and `HANDOFF.md` (superseded by this doc for the unified program).
