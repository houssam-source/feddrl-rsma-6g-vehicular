# UNIFIED AXIS-WAVE — Verification & Experiment Report

_Generated programmatically by awhs_unified/eval/build_unified_report.py from results/unified/*.json only. Deadline context: IEEE IoTJ special issue, submission 2027-01-31._

## 0. Environment & provenance (Phase 0)

- node: HPC node 68f5c03047bf: 144 cores, 251 GB RAM, 1x RTX 4090 24 GB (SHARED, multi-user) | torch 2.7.1+cu126 | cuda_available True
- sim.verify baseline: 5/5 PASS
- GPU at audit: 98% util, ~3200 MiB free (other user's eval job — never touched)
- missing libs: pytest, sklearn, torchvision, cv2 (-> stdlib unittest, numpy calibration, torch-native encoders)
- real datasets on disk: none found

## 1. Structural gates (V1/V2)

### V1 fusion-identity gate (dead-sink vs legacy)

- dead-sink hier-vs-flat residual: **2.498e-16** (gate < 1e-12: **PASS**)
- legacy conflict->Theta residual: **8.860e-01** (Phase-1 FAIL reproduced in regression test)

### V2 line-cap exploit, Level-2 fix (beta=0.4)

| geometry | cap OFF leaf FA | cap ON leaf FA | cap OFF region FA | cap ON region FA | L2 hits |
|---|---|---|---|---|---|
| scatter | 0.0035 | 0.0028 | 0.0046 | 0.0021 | 18.7 |
| single_line | 0.0007 | 0.0019 | 0.0029 | 0.0042 | 1.8 |
| multi_line | 0.0053 | 0.0069 | 0.0050 | 0.0017 | 31.6 |

## 2. Ablation ladder A2-A10

### A-blade: leaf accuracy / leaf FA per scenario

| ablation | clean | beta02 | beta04 | correlated | replay_stale | modality_dropout |
|---|---|---|---|---|---|---|
| A1_full | 0.967 / 0.0005 | 0.945 / 0.0015 | 0.908 / 0.0039 | 0.824 / 0.0055 | 0.928 / 0.0022 | 0.696 / 0.0100 |
| A2_-visual | 0.929 / 0.0018 | 0.897 / 0.0050 | 0.855 / 0.0051 | 0.793 / 0.0065 | 0.875 / 0.0049 | 0.889 / 0.0045 |
| A3_-temporal | 0.991 / 0.0000 | 0.968 / 0.0002 | 0.932 / 0.0019 | 0.833 / 0.0050 | 0.960 / 0.0007 | 0.770 / 0.0081 |
| A4_-calibration | 0.970 / 0.0007 | 0.941 / 0.0016 | 0.899 / 0.0040 | 0.826 / 0.0052 | 0.930 / 0.0022 | 0.698 / 0.0108 |
| A5_-deadsink | 0.979 / 0.0020 | 0.968 / 0.0022 | 0.931 / 0.0028 | 0.834 / 0.0041 | 0.960 / 0.0020 | 0.735 / 0.0206 |
| A6_-linequorum | 0.973 / 0.0005 | 0.945 / 0.0009 | 0.906 / 0.0037 | 0.829 / 0.0057 | 0.924 / 0.0023 | 0.700 / 0.0106 |
| A8_-pca | 0.971 / 0.0007 | 0.936 / 0.0017 | 0.907 / 0.0033 | 0.825 / 0.0048 | 0.927 / 0.0028 | 0.689 / 0.0106 |
| A9_omni | 0.970 / 0.0007 | 0.942 / 0.0015 | 0.905 / 0.0043 | 0.825 / 0.0054 | 0.924 / 0.0027 | 0.701 / 0.0118 |
| A9_axisbroken | 0.948 / 0.0008 | 0.915 / 0.0033 | 0.879 / 0.0047 | 0.842 / 0.0061 | 0.905 / 0.0041 | 0.696 / 0.0158 |
| A10_-gating | 0.966 / 0.0009 | 0.939 / 0.0018 | 0.902 / 0.0038 | 0.826 / 0.0053 | 0.930 / 0.0024 | 0.690 / 0.0110 |

*(cell = mean line accuracy / mean leaf false-accept rate; 15 seeds x episodes per config_unified.yaml)*

### Communication/energy overhead (A1 vs A8/A9/A10)

| ablation | msg/episode | bytes/episode | energy J/episode | consistency-KL |
|---|---|---|---|---|
| A1_full | 6674.1 | 132003.1 | 19.6264 | 0.0634 |
| A2_-visual | 6727.0 | 132851.2 | 19.6288 | 0.0390 |
| A3_-temporal | 6653.3 | 131671.3 | 19.6255 | 0.0698 |
| A4_-calibration | 6671.8 | 131962.4 | 19.6263 | 0.0633 |
| A5_-deadsink | 6759.1 | 133361.1 | 19.6302 | 0.0000 |
| A6_-linequorum | 6672.7 | 131985.0 | 19.6264 | 0.0627 |
| A8_-pca | 6674.2 | 132000.0 | 19.6264 | 0.0620 |
| A9_omni | 6732.9 | 133201.5 | 19.6304 | 0.0651 |
| A9_axisbroken | 4034.6 | 78623.2 | 19.4519 | 0.0202 |
| A10_-gating | 6943.7 | 136313.6 | 19.6385 | 0.0000 |

## 3. S1 liveness sweep

### S1 liveness/robustness sweep (11-point beta grid)

| beta | line acc | leaf FA | accept rate | level-2 hits |
|---|---|---|---|---|
| 0.00 | 0.970 | 0.0005 | 0.000 | 0.58 |
| 0.05 | 0.963 | 0.0008 | 0.000 | 1.07 |
| 0.10 | 0.958 | 0.0010 | 0.000 | 1.22 |
| 0.15 | 0.947 | 0.0012 | 0.000 | 1.83 |
| 0.20 | 0.938 | 0.0020 | 0.000 | 2.99 |
| 0.25 | 0.929 | 0.0020 | 0.000 | 4.49 |
| 0.30 | 0.922 | 0.0030 | 0.000 | 7.56 |
| 0.35 | 0.920 | 0.0029 | 0.000 | 11.42 |
| 0.40 | 0.909 | 0.0031 | 0.000 | 17.89 |
| 0.45 | 0.894 | 0.0040 | 0.000 | 31.49 |
| 0.50 | 0.884 | 0.0037 | 0.000 | 47.64 |

## 4. S2 exact-E8 regime

### S2 exact-E8: weak arbiter prior, concentrated claims (Wilson 95% CIs; unified = leaf FA, flat_core = region FA)

| system | beta | p_d | cap OFF FA [CI] | cap ON FA [CI] | verdict |
|---|---|---|---|---|---|
| unified | 0.4 | 0.5 | 0.0183 [0.01439, 0.02320] | 0.0189 [0.01493, 0.02388] | no_gain |
| unified | 0.4 | 0.6 | 0.0155 [0.01192, 0.02005] | 0.0149 [0.01145, 0.01944] | no_gain |
| unified | 0.4 | 0.8 | 0.0028 [0.00150, 0.00508] | 0.0028 [0.00156, 0.00520] | no_gain |
| unified | 0.4 | 0.95 | 0.0013 [0.00055, 0.00315] | 0.0014 [0.00058, 0.00322] | no_gain |
| unified | 0.5 | 0.5 | 0.0189 [0.01491, 0.02386] | 0.0163 [0.01267, 0.02100] | no_gain |
| unified | 0.5 | 0.6 | 0.0155 [0.01194, 0.02007] | 0.0157 [0.01215, 0.02034] | no_gain |
| unified | 0.5 | 0.8 | 0.0026 [0.00139, 0.00488] | 0.0027 [0.00146, 0.00502] | no_gain |
| unified | 0.5 | 0.95 | 0.0012 [0.00049, 0.00300] | 0.0010 [0.00039, 0.00275] | no_gain |
| flat_core | 0.4 | 0.5 | 0.0000 [0.00000, 0.00107] | 0.0001 [0.00001, 0.00133] | no_gain |
| flat_core | 0.4 | 0.6 | 0.0006 [0.00015, 0.00202] | 0.0003 [0.00007, 0.00169] | mitigated |
| flat_core | 0.4 | 0.8 | 0.0029 [0.00161, 0.00529] | 0.0032 [0.00181, 0.00564] | no_gain |
| flat_core | 0.4 | 0.95 | 0.0040 [0.00242, 0.00669] | 0.0031 [0.00176, 0.00555] | mitigated |
| flat_core | 0.5 | 0.5 | 0.0002 [0.00003, 0.00145] | 0.0001 [0.00000, 0.00120] | mitigated |
| flat_core | 0.5 | 0.6 | 0.0007 [0.00022, 0.00224] | 0.0006 [0.00015, 0.00202] | no_gain |
| flat_core | 0.5 | 0.8 | 0.0031 [0.00171, 0.00546] | 0.0027 [0.00146, 0.00502] | no_gain |
| flat_core | 0.5 | 0.95 | 0.0045 [0.00279, 0.00729] | 0.0035 [0.00201, 0.00599] | mitigated |

## 5. S3 multi-modal attacks

### S3 multi-modal attack detection

| attack | leaf FA | line acc | flags fired (mean/episode) |
|---|---|---|---|
| cross_modal_spoof | 0.0000 | 0.999 | {'cross_modal_mismatch': 374.48333333333335} |
| gps_sybil | 0.0000 | 0.998 | {'cross_modal_mismatch': 353.76666666666665} |
| stale_replay | 0.0000 | 1.000 | {'cross_modal_mismatch': 356.2, 'replay_stale': 795.5666666666667} |

## 6. A0 committed baselines (core paper)

| committed artifact | key numbers (verbatim from JSON) |
|---|---|
| benchmark | grid=8, n_agents=64, rounds=40, inject_round=10 |
| robustness |  |

*A0 = committed core-paper artifacts (results/*.json), untouched; unified-system comparisons live in A1 above.*

## 7. Verification ledger & pre-submission gap matrix

| claim | status | evidence |
|---|---|---|
| V1 fusion associativity (dead-sink) | SETTLED | residual 2.5e-16 < 1e-12; legacy re-proven non-associative (0.89) |
| V2 line-cap exploit closure | PARTIAL / SCOPED | leaf FA <= ~1e-2 across geometries at full prior; differential for Level-2 quantified under weak-prior S2 cells |
| Confidence calibration (A4) | SETTLED | ECE 0.001 -> 0.000 on TEST, T fitted on VAL only |
| Temporal causality | SETTLED | unit test: perturbed future token -> exact 0.0 change at earlier positions (tests/unified/test_blocks.py) |
| Backward compatibility | SETTLED | python3 -m sim.verify 5/5 before and after (S5) |
| Data provenance | PARTIAL / SCOPED | no real UAV video/RF dataset exists on the node; all results are physics-simulated digital twin; ingestion pipeline built + fixture-tested but unvalidated on field data |
| Manager ID/OOD (A7/E6) | OPEN BLOCKER | ood cells=['ood_combo_1', 'ood_combo_2', 'ood_combo_3']; qlora_on_test={} |

## 8. Figures

![fig2](results/unified/figs/fig2_ablation_benchmark.png)
![fig3](results/unified/figs/fig3_attack_geometry_and_e8.png)
![fig4](results/unified/figs/fig4_pca_pareto.png)
![fig5](results/unified/figs/fig5_stage_latency_breakdown.png)
![fig6](results/unified/figs/fig6_calibration_and_replay_detection.png)
![fig7](results/unified/figs/fig7_beams_and_federation_gating.png)
![fig8](results/unified/figs/fig8_qlora_training_and_ood.png)