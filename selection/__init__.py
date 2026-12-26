"""Inference-time controller selection (Sec. 4.6): trial-and-choose harness.

counterfactual.py - per-tier one-step evaluation in deep-copied environments with
                    state-hash mutation checks and batched (vectorized) evaluation.
rules.py          - oracle-argmax, windowed majority vote, EMA advantage vote,
                    subset-trial with predicted utilities.
predictor.py      - small MLP regression head predicting per-tier utility from context.
metrics.py        - thrashing rate, regret-to-oracle, headroom, Pareto points.
"""

from .counterfactual import BatchedTierEvaluator, TIERS, TierEvaluators, state_hash
from .rules import OracleSelector, WindowedVoteSelector, EMAAdvantageSelector, SubsetTrialSelector
from .metrics import thrashing_rate, regret_to_oracle, headroom, pareto_point
