**Communication and training-overhead sensitivity to the aggregation interval $\tau$ in the default throughput-oriented setting. The best results are shown in bold; second-best are underlined.**

| Configuration | # Aggregations | UL Comm. (MB) | DL Comm. (MB) | Total Comm. (MB) | Train Time (s) | Utility |
| --- | --- | --- | --- | --- | --- | --- |
| Meta-DQN (adaptive) | 20.6 ± 4.1 | 79.7 ± 15.7 | 79.5 ± 15.7 | 159.2 ± 31.5 | 138.3 ± 7.4 | 0.337 ± 0.130 |
| tau = 1 | 100 | 386.2 ± 0.0 | 385.9 ± 0.0 | 772.1 ± 0.0 | 170.0 ± 42.7 | 0.261 ± 0.043 |
| tau = 2 | 50 | 193.2 ± 0.0 | 193.0 ± 0.0 | 386.2 ± 0.0 | 157.3 ± 7.5 | **0.373 ± 0.128** |
| tau = 4 | 25 | 96.7 ± 0.0 | 96.5 ± 0.0 | 193.2 ± 0.0 | <u>120.6 ± 41.1</u> | 0.344 ± 0.123 |
| tau = 8 | <u>12</u> | <u>46.5 ± 0.0</u> | <u>46.3 ± 0.0</u> | <u>92.9 ± 0.0</u> | 128.6 ± 6.8 | 0.315 ± 0.079 |
| tau = 16 | **6** | **23.4 ± 0.0** | **23.2 ± 0.0** | **46.5 ± 0.0** | **89.2 ± 36.4** | <u>0.345 ± 0.132</u> |
