# HALTED (2027-01-01, deliberate decision — not a crash):
# Unified decision labels from manager_dataset_unified.jsonl degenerated to a
# single oracle class (test split: probe = 100%, see
# results/unified/manager_eval_unified.json id_stats.rule_action_mix) because
# feat_rows carry the GLOBAL fleet fold, which cannot reach the acceptance
# quorum on a spatially heterogeneous world. Training on single-class labels
# would produce a meaningless classifier — deliberately skipped.
#
# Next step (roadmap): regenerate the dataset with LEAF (line-level) feature
# rows (engine already computes them for metrics), then rerun export +
# QLoRA/CPU-LoRA. GPU QLoRA remains blocked by shared-GPU occupancy
# (results/unified/qlora_blocker.json). The committed core adapter
# (manager_eval.json: 99.995% agreement, 25,600 held-out decisions) stays the
# manager evidence for the manuscript.
