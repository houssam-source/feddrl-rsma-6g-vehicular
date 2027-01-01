import json

from awhs_unified.config import load_cfg
from awhs_unified.twin.digital_twin import AB, ClosedLoop

cfg = load_cfg()
for geo in ("scatter", "single_line", "multi_line"):
    for capon in (True, False):
        accs, fas, rfas = [], [], []
        for sd in (42, 43, 44):
            cl = ClosedLoop(cfg, seed=sd + hash(geo) % 1000,
                            ab=AB(line_quorum=capon))
            r = cl.run_episode(rounds=24, beta=0.4, geometry=geo)
            accs.append(r["line_accuracy_mean"])
            fas.append(r["line_fa_rate"])
            rfas.append(r["region_fa_rate"] if r["region_fa_rate"]
                        is not None else -1)
        print(f"{geo:12s} cap={int(capon)} line_acc={sum(accs)/3:.3f} "
              f"line_fa={sum(fas)/3:.4f} reg_fa={sum(rfas)/3:.4f} "
              f"purge_end={r['purge_curve'][-1]:.3f}")
