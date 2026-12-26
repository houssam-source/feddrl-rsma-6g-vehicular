**Communication and training-overhead sensitivity to the aggregation interval $\tau$ in the default throughput-oriented setting. The best results are shown in bold; second-best are underlined.**

| Configuration | # Aggregations | UL Comm. (MB) | DL Comm. (MB) | Total Comm. (MB) | Train Time (s) | Utility |
| --- | --- | --- | --- | --- | --- | --- |
| Meta-DQN (adaptive) | 16.5 ± 3.7 | 64.0 ± 14.4 | 63.8 ± 14.4 | 127.8 ± 28.8 | **60.6 ± 3.4** | 0.296 ± 0.039 |
| tau = 1 | 100 | 386.2 ± 0.0 | 385.9 ± 0.0 | 772.1 ± 0.0 | 170.0 ± 17.6 | 0.261 ± 0.018 |
| tau = 2 | 50 | 193.2 ± 0.0 | 193.0 ± 0.0 | 386.2 ± 0.0 | 157.3 ± 3.1 | **0.373 ± 0.053** |
| tau = 4 | 25 | 96.7 ± 0.0 | 96.5 ± 0.0 | 193.2 ± 0.0 | 120.6 ± 17.0 | 0.344 ± 0.051 |
| tau = 8 | <u>12</u> | <u>46.5 ± 0.0</u> | <u>46.3 ± 0.0</u> | <u>92.9 ± 0.0</u> | 128.6 ± 2.8 | 0.315 ± 0.033 |
| tau = 16 | **6** | **23.4 ± 0.0** | **23.2 ± 0.0** | **46.5 ± 0.0** | <u>89.2 ± 15.0</u> | <u>0.345 ± 0.055</u> |
