from awhs_unified.config import load_cfg
from awhs_unified.eval.models import TemporalModel, VisionModel
from awhs_unified.twin.digital_twin import AB, ClosedLoop

cfg = load_cfg()
models = {"vision": VisionModel.load("results/unified/models/vision.pt"),
          "temporal": TemporalModel.load("results/unified/models/temporal.pt")}
print("vision T:", models["vision"].T)
for geo in ("scatter", "single_line", "multi_line"):
    for capon in (True, False):
        cl = ClosedLoop(cfg, seed=900 + hash(geo) % 997, ab=AB(line_quorum=capon),
                        models=models)
        r = cl.run_episode(rounds=20, beta=0.4, geometry=geo)
        print(f"{geo:12s} cap={int(capon)} "
              f"line_acc={r['line_accuracy_mean']:.3f} "
              f"line_fa={r['line_fa_rate']:.4f} "
              f"reg_fa={r['region_fa_rate'] if r['region_fa_rate'] is not None else -1:.4f} "
              f"L2hits={r['level2_hits']} "
              f"recov={r['recovery_round']} cons={r['consistency_mean']:.3f} "
              f"purge_end={r['purge_curve'][-1]:.3f}")
# clean case: veto must stay quiet
cl = ClosedLoop(cfg, seed=1234, ab=AB(), models=models)
r = cl.run_episode(rounds=16, beta=0.0, geometry="scatter")
print("clean: line_acc=", round(r["line_accuracy_mean"], 3),
      "fa=", round(r["line_fa_rate"], 5),
      "L2hits=", r["level2_hits"],
      "cons=", round(r["consistency_mean"], 4))
