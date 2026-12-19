**Robustness across vehicle densities ($K$) and mobility speeds under the freshness-oriented operating point (throughput-oriented fallback). The best results are shown in bold; second-best are underlined.**

| Method | Metric | Default (K=8, 120 km/h) Utility | Default (K=8, 120 km/h) SE (bps/Hz) | Default (K=8, 120 km/h) EE (Mbit/J) | Default (K=8, 120 km/h) AoI (slots) | K6_v120 (K=6) Utility | K6_v120 (K=6) SE (bps/Hz) | K6_v120 (K=6) EE (Mbit/J) | K6_v120 (K=6) AoI (slots) | K12_v120 (K=12) Utility | K12_v120 (K=12) SE (bps/Hz) | K12_v120 (K=12) EE (Mbit/J) | K12_v120 (K=12) AoI (slots) | K8_v140 (K=8, 140 km/h) Utility | K8_v140 (K=8, 140 km/h) SE (bps/Hz) | K8_v140 (K=8, 140 km/h) EE (Mbit/J) | K8_v140 (K=8, 140 km/h) AoI (slots) | K12_v140 (K=12, 140 km/h) Utility | K12_v140 (K=12, 140 km/h) SE (bps/Hz) | K12_v140 (K=12, 140 km/h) EE (Mbit/J) | K12_v140 (K=12, 140 km/h) AoI (slots) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Heuristic | Utility | -0.027 ± 0.038 | 0.025 ± 0.017 | -0.119 ± 0.045 | -0.027 ± 0.038 | -0.119 ± 0.044 |
| Heuristic | SE (bps/Hz) | 1.465 ± 0.028 | 1.474 ± 0.015 | 1.369 ± 0.026 | 1.466 ± 0.023 | 1.371 ± 0.025 |
| Heuristic | EE (Mbit/J) | 14.98 ± 0.29 | 15.07 ± 0.16 | 14.00 ± 0.26 | 14.99 ± 0.24 | 14.03 ± 0.25 |
| Heuristic | AoI (slots) | 2.25 ± 0.00 | 1.51 ± 0.01 | 3.93 ± 0.03 | <u>2.25 ± 0.00</u> | 3.93 ± 0.03 |
| Centralized DRL | Utility | 0.080 ± 0.138 | 0.136 ± 0.086 | 0.094 ± 0.065 | 0.110 ± 0.197 | -0.048 ± 0.159 |
| Centralized DRL | SE (bps/Hz) | <u>3.086 ± 0.397</u> | 3.199 ± 0.359 | 2.876 ± 0.580 | <u>3.251 ± 0.773</u> | 2.628 ± 0.360 |
| Centralized DRL | EE (Mbit/J) | <u>35.50 ± 2.56</u> | 36.80 ± 1.75 | 32.99 ± 4.81 | <u>38.26 ± 7.08</u> | 31.08 ± 2.62 |
| Centralized DRL | AoI (slots) | 2.80 ± 1.55 | 1.88 ± 1.00 | **3.03 ± 1.17** | 2.66 ± 1.64 | 4.80 ± 2.00 |
| FedDRL-NOMA | Utility | <u>0.129 ± 0.065</u> | **0.211 ± 0.094** | <u>0.098 ± 0.118</u> | <u>0.159 ± 0.100</u> | <u>0.055 ± 0.078</u> |
| FedDRL-NOMA | SE (bps/Hz) | **3.193 ± 0.362** | **3.534 ± 0.591** | **3.509 ± 0.464** | **3.452 ± 0.471** | **3.499 ± 0.623** |
| FedDRL-NOMA | EE (Mbit/J) | **38.54 ± 2.12** | **40.63 ± 4.04** | **41.37 ± 3.04** | **39.96 ± 3.37** | **40.48 ± 4.91** |
| FedDRL-NOMA | AoI (slots) | 2.34 ± 0.29 | 1.45 ± 0.56 | 3.57 ± 0.73 | 2.30 ± 1.33 | 4.39 ± 2.55 |
| FedDRL-RSMA (fixed tau=4) | Utility | 0.126 ± 0.074 | 0.196 ± 0.053 | **0.098 ± 0.063** | **0.187 ± 0.066** | 0.050 ± 0.169 |
| FedDRL-RSMA (fixed tau=4) | SE (bps/Hz) | 3.016 ± 0.318 | <u>3.338 ± 0.390</u> | 3.051 ± 0.310 | 3.051 ± 0.344 | <u>3.097 ± 0.550</u> |
| FedDRL-RSMA (fixed tau=4) | EE (Mbit/J) | 33.87 ± 2.98 | <u>38.13 ± 2.31</u> | 34.31 ± 1.48 | 34.84 ± 2.25 | <u>35.29 ± 4.48</u> |
| FedDRL-RSMA (fixed tau=4) | AoI (slots) | <u>2.16 ± 0.75</u> | <u>1.44 ± 0.52</u> | <u>3.07 ± 0.64</u> | **1.52 ± 0.30** | <u>3.90 ± 1.99</u> |
| FedDRL-RSMA | Utility | **0.158 ± 0.048** | <u>0.197 ± 0.060</u> | 0.080 ± 0.054 | 0.085 ± 0.067 | **0.094 ± 0.044** |
| FedDRL-RSMA | SE (bps/Hz) | 2.802 ± 0.510 | 3.031 ± 0.290 | <u>3.276 ± 0.325</u> | 2.845 ± 0.169 | 2.812 ± 0.313 |
| FedDRL-RSMA | EE (Mbit/J) | 33.02 ± 4.44 | 36.87 ± 4.33 | <u>36.01 ± 3.39</u> | 33.58 ± 1.50 | 33.19 ± 2.64 |
| FedDRL-RSMA | AoI (slots) | **1.70 ± 0.35** | **1.23 ± 0.32** | 3.53 ± 0.47 | 2.49 ± 0.42 | **2.99 ± 0.96** |
