"""Block 4: AoI & trust arbitration (dead-sink fusion + two-level line cap).
Full arbiter (AoI freshness gate, physics veto wiring, ValidatedBelief) lands
in Phase 3; Phase 1 ships the operator + cap + invariant proofs."""
from awhs_unified.arbitration.fusion_ds import (
    HYPOTHESES_DS, SINK, THETA, VACUOUS_DS,
    combine_conjunctive_ds, decide_ds, discount_ds, fold_ds,
    simple_support_fold_ds, tally_ds,
)
from awhs_unified.arbitration.line_cap import (
    QuorumCapResult, line_quorum_cap, per_line_cap,
)

__all__ = [
    "HYPOTHESES_DS", "SINK", "THETA", "VACUOUS_DS",
    "combine_conjunctive_ds", "decide_ds", "discount_ds", "fold_ds",
    "simple_support_fold_ds", "tally_ds",
    "QuorumCapResult", "line_quorum_cap", "per_line_cap",
]
