**Operating-point weight sweep $(w_{\mathrm{SE}}, w_{\mathrm{EE}}, w_{\mathrm{AoI}})$ in the default scenario. The best results are shown in bold; second-best are underlined.**

| Operating Point | Weights (w_{SE}, w_{EE}, w_{AoI}) | FedDRL-RSMA SE (bps/Hz) | FedDRL-RSMA EE (Mbit/J) | FedDRL-RSMA AoI (slots) | FedDRL-RSMA Utility | FedDRL-NOMA Utility | Heuristic Utility |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Throughput-oriented | (0.5, 0.2, 0.3) | 2.737 ± 0.185 | 33.01 ± 1.82 | <u>2.71 ± 0.63</u> | <u>0.296 ± 0.039</u> | <u>0.400 ± 0.029</u> | <u>0.108 ± 0.017</u> |
| Energy-oriented | (0.2, 0.6, 0.2) | **3.014 ± 0.191** | **35.45 ± 1.52** | 4.28 ± 1.03 | **0.382 ± 0.046** | **0.480 ± 0.046** | **0.137 ± 0.017** |
| Freshness-oriented | (0.2, 0.2, 0.6) | <u>2.963 ± 0.207</u> | <u>34.38 ± 1.55</u> | **2.60 ± 0.43** | 0.083 ± 0.045 | 0.129 ± 0.027 | -0.027 ± 0.016 |
