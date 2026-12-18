**Robustness of the A* controllers (freshness-oriented weights, 5 seeds, mean $\pm$ 95% CI). The best results are shown in bold; second-best are underlined.**

| Controller | Default (K = 8) Utility | Default (K = 8) SE (bps/Hz) | Default (K = 8) EE (Mbit/J) | Default (K = 8) AoI (slots) | Default (K = 8) Decision (ms) | K12_v140 (K = 12, 140 km/h) Utility | K12_v140 (K = 12, 140 km/h) SE (bps/Hz) | K12_v140 (K = 12, 140 km/h) EE (Mbit/J) | K12_v140 (K = 12, 140 km/h) AoI (slots) | K12_v140 (K = 12, 140 km/h) Decision (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FedDRL-RSMA (paper greedy) | **0.200 ± 0.038** | **3.104 ± 0.368** | **35.36 ± 2.41** | **1.45 ± 0.47** | **2.37 ± 0.11** | **0.013 ± 0.077** | **2.995 ± 0.493** | **35.80 ± 3.51** | **4.34 ± 1.74** | **2.65 ± 0.03** |
| FedDRL-RSMA + $A^*$ | 0.096 ± 0.108 | 2.894 ± 0.285 | 33.04 ± 2.82 | 2.35 ± 0.92 | 41.69 ± 0.56 | <u>-0.299 ± 0.050</u> | 2.116 ± 0.340 | 25.31 ± 2.57 | 9.00 ± 2.06 | 41.99 ± 0.58 |
| FedDRL-RSMA + $A^*$ (belief) | 0.033 ± 0.147 | <u>2.955 ± 0.268</u> | <u>33.72 ± 2.42</u> | 3.23 ± 1.38 | 41.25 ± 0.55 | -0.336 ± 0.057 | <u>2.250 ± 0.282</u> | <u>26.94 ± 1.87</u> | 10.50 ± 2.16 | <u>34.46 ± 0.12</u> |
| FedDRL-RSMA + $A^*$ ($d=2$) | <u>0.112 ± 0.092</u> | 2.937 ± 0.292 | 33.52 ± 2.69 | <u>2.19 ± 0.67</u> | <u>40.20 ± 0.82</u> | -0.306 ± 0.042 | 2.074 ± 0.361 | 24.79 ± 2.78 | <u>8.84 ± 1.88</u> | 35.48 ± 0.21 |
