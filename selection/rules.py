"""Selection rules (Sec. 4.6). Each rule sees the counterfactual tier outcomes
{tier: (utility, latency_ms)} of the current slot and returns the tier to execute.
All rules track their switch history for thrashing-rate reporting."""

from __future__ import annotations

import numpy as np

from .counterfactual import TIERS

TIER_LATENCY_NORM = {"greedy": 2.0, "beam": 12.0, "full": 30.7}  # reference CPU ms (Sec. 4.6)


class BaseSelector:
    name = "base"

    def __init__(self):
        self.switches = 0
        self.slots = 0
        self.current = "greedy"

    def _commit(self, tier):
        if tier != self.current:
            self.switches += 1
        self.slots += 1
        self.current = tier
        return tier

    def thrashing_rate(self):
        return self.switches / max(self.slots, 1)


class OracleSelector(BaseSelector):
    """Oracle-argmax reference. lam = 0: pure utility upper bound (headroom reference);
    lam > 0: the Sec. 4.6 rule u*(t) = argmax_u [V(u) - lam * T(u)], T(u) normalized
    to the full-A* latency."""

    name = "oracle"

    def __init__(self, lam: float = 0.0):
        super().__init__()
        self.lam = lam

    def select(self, cf: dict, features=None, env=None) -> str:
        best, bt = None, -1e18
        for t in TIERS:
            v, _ = cf[t]
            score = v - self.lam * (TIER_LATENCY_NORM[t] / TIER_LATENCY_NORM["full"])
            if score > bt:
                best, bt = t, score
        return self._commit(best)


class WindowedVoteSelector(BaseSelector):
    """Sliding window of counterfactual rankings; majority wins; min dwell tau_min."""

    def __init__(self, W: int, tau_min: int = 2):
        super().__init__()
        self.W = W
        self.tau_min = tau_min
        self.window = []
        self.since_switch = 10**9
        self.name = f"windowed-W{W}"

    def select(self, cf: dict, features=None, env=None) -> str:
        winner = max(TIERS, key=lambda t: cf[t][0])
        self.window.append(winner)
        if len(self.window) > self.W:
            self.window.pop(0)
        votes = {t: self.window.count(t) for t in TIERS}
        cand = max(TIERS, key=lambda t: (votes[t], -TIERS.index(t)))
        if cand != self.current and self.since_switch >= self.tau_min:
            self.switches += 1
            self.current = cand
            self.since_switch = 0
        else:
            self.since_switch += 1
        self.slots += 1
        return self.current


class EMAAdvantageSelector(BaseSelector):
    """Per-tier EMA of the counterfactual advantage vs the best other tier."""

    def __init__(self, decay: float = 0.9):
        super().__init__()
        self.decay = decay
        self.ema = {t: 0.0 for t in TIERS}
        self.name = "ema-advantage"

    def select(self, cf: dict, features=None, env=None) -> str:
        vals = {t: cf[t][0] for t in TIERS}
        for t in TIERS:
            others = [vals[o] for o in TIERS if o != t]
            adv = vals[t] - max(others)
            self.ema[t] = self.decay * self.ema[t] + (1 - self.decay) * adv
        return self._commit(max(TIERS, key=lambda t: self.ema[t]))


class SubsetTrialSelector(BaseSelector):
    """Always trial greedy; trial expensive tiers only when a trigger fires; untrialed
    tiers scored by the prediction head. Triggers [ASSUMPTION]: greedy utility < 0,
    belief error above threshold, or mean AoI surge (positive slope)."""

    def __init__(self, predictor, cfg: dict):
        super().__init__()
        self.pred = predictor
        scfg = cfg["agents"]["selection"]
        self.thr_belief = float(scfg.get("trigger_belief_err", 0.15))
        self.thr_aoi = float(scfg.get("trigger_aoi_slope", 0.02))
        self.aoi_prev = None
        self.fired = 0
        self.name = "subset"

    @property
    def firing_rate(self):
        return self.fired / max(self.slots, 1)

    def select(self, cf: dict, features: dict | None = None, env=None) -> str:
        greedy_v, _ = cf["greedy"]
        trigger = greedy_v < 0.0
        if env is not None and env.K_U > 0:
            aoi_norm = np.minimum(env.aoi.delta[: env.K_U] / env.aoi.delta_clip, 1.0)
            slope = float(np.mean(aoi_norm - self.aoi_prev)) if self.aoi_prev is not None else 0.0
            self.aoi_prev = aoi_norm
            if slope > self.thr_aoi:
                trigger = True
            belief_err = float(np.mean(np.abs(env.belief.expected_aoi(env.aoi.delta)
                                               - env.aoi.delta[: env.K_U]) / env.aoi.delta_clip))
            if belief_err > self.thr_belief:
                trigger = True
        self.slots += 1
        if not trigger or self.pred is None:
            return self._commit("greedy")
        self.fired += 1
        scores = {}
        for t in TIERS:
            v, _ = cf[t]
            scores[t] = v if v is not None else self.pred.predict(features, t)
        return self._commit(max(TIERS, key=lambda t: scores[t]))


class WeightAwareWindowSelector(BaseSelector):
    """Rule 4 (new): regime-dependent window — small W under freshness (per-slot reactive
    decisions), large W under throughput/energy weights."""

    def __init__(self, weights, W_fresh: int = 1, W_rate: int = 8, tau_min: int = 2):
        super().__init__()
        w_aoi = float(np.asarray(weights)[2])
        W = W_fresh if w_aoi >= 0.5 else W_rate
        self.inner = WindowedVoteSelector(W, tau_min)
        self.name = f"weight-aware-W{W}"

    def select(self, cf: dict, features=None, env=None) -> str:
        tier = self.inner.select(cf, features, env)
        self.switches = self.inner.switches
        self.slots = self.inner.slots
        self.current = tier
        return tier


class DecimatedSelector(BaseSelector):
    """Rule 5 wrapper: sensing-interval decimation. Counterfactuals are evaluated only
    every k-th slot; between sensings the last voted tier is executed. Effective per-slot
    latency = (sum of tier latencies) / k."""

    def __init__(self, inner: BaseSelector, k: int):
        super().__init__()
        self.inner = inner
        self.k = int(k)
        self.name = f"{inner.name}-k{k}"

    def select(self, cf: dict | None, features=None, env=None) -> str:
        if cf is None:
            self.slots += 1
            return self.current
        tier = self.inner.select(cf, features, env)
        self.switches = self.inner.switches
        self.slots = self.inner.slots
        self.current = tier
        return tier
