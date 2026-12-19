"""Dynamic manager (Layer 2): per-slot controller selection for the FedDRL-RSMA stack.

The manager watches cheap, interpretable signals — uRLLC AoI level, shared-belief
prediction error, and a utility-dip detector — and dynamically picks which Stage-1
controller executes the next mini-slot:

    greedy  : masked greedy DQN rollout          (~2 ms, always safe)
    beam    : A* with a small node budget         (~10-15 ms)
    full    : A* with the full terminal budget    (~40 ms)

Selection uses thresholds with hysteresis and a minimum interval between full plans, so
the expensive planner is invoked exactly when the expected value of planning is highest
(regime transitions, AoI surge risk, belief misprediction). All selected controllers are
feasible by construction (masked action spaces), and the manager never emits radio
variables itself — it only *chooses among verified controllers*.

Config: agents.manager (see config.yaml). The same interface is the integration point
for a learned (Meta-DQN or fine-tuned LLM) policy later: replace `select()`.
"""

from __future__ import annotations

import time

import numpy as np

from .astar import AStarScheduler, greedy_schedule


class DynamicManager:
    def __init__(self, env, q_net, actor, cfg_manager: dict):
        self.env = env
        self.q_net = q_net
        self.actor = actor
        mcfg = dict(cfg_manager)
        beam = mcfg.get("beam", {})
        full = mcfg.get("full", {})
        self.sched_beam = AStarScheduler(env, q_net, actor,
                                         max_nodes=int(beam.get("max_nodes", 80)),
                                         early_stop=int(beam.get("early_stop", 8)),
                                         use_belief_scoring=False)
        self.sched_full = AStarScheduler(env, q_net, actor,
                                         max_nodes=int(full.get("max_nodes", 300)),
                                         early_stop=int(full.get("early_stop", 25)),
                                         use_belief_scoring=False)
        w = mcfg.get("weights", {})
        self.w_aoi = float(w.get("aoi", 1.0))
        self.w_belief = float(w.get("belief_err", 2.0))
        self.w_dip = float(w.get("dip", 1.0))
        t = mcfg.get("thresholds", {})
        self.thr_beam = float(t.get("beam", 0.45))
        self.thr_full = float(t.get("full", 0.8))
        self.hysteresis = float(mcfg.get("hysteresis", 0.05))
        self.min_full_interval = int(mcfg.get("min_full_interval", 6))
        self.ema_decay = float(mcfg.get("utility_ema", 0.9))

        self.slots_since_full = 10**9
        self.current = "greedy"
        self.util_ema: float | None = None
        self.belief_err_ema = 0.0
        self._last_util = 0.0
        self.stats = {"greedy": 0, "beam": 0, "full": 0}

    # ------------------------------------------------------------------ signals
    def _signals(self, prev_expected_aoi: np.ndarray | None, realized_aoi: np.ndarray):
        env = self.env
        aoi_norm = np.minimum(env.aoi.delta[: env.K_U] / env.aoi.delta_clip, 1.0) if env.K_U else np.zeros(0)
        aoi_score = float(np.mean(aoi_norm)) if aoi_norm.size else 0.0
        if prev_expected_aoi is not None and env.K_U > 0:
            err = np.abs(prev_expected_aoi - realized_aoi[: env.K_U]) / env.aoi.delta_clip
            err = float(np.mean(err))
            self.belief_err_ema = 0.9 * self.belief_err_ema + 0.1 * err
        dip = 0.0
        if self.util_ema is not None:
            dip = max(0.0, (self.util_ema - self._last_util) / max(abs(self.util_ema), 0.05))
        score = self.w_aoi * aoi_score + self.w_belief * self.belief_err_ema + self.w_dip * dip
        return score

    def select(self, score: float) -> str:
        if (score >= self.thr_full + self.hysteresis
                and self.slots_since_full >= self.min_full_interval):
            tier = "full"
        elif score >= self.thr_beam + (0 if self.current != "full" else self.hysteresis):
            tier = "beam"
        else:
            tier = "greedy"
        # hysteresis: do not drop a tier unless clearly below its threshold
        order = {"greedy": 0, "beam": 1, "full": 2}
        if order[tier] < order[self.current]:
            low_thr = self.thr_full if self.current == "full" else self.thr_beam
            if score >= low_thr - self.hysteresis:
                tier = self.current
        if tier == "full":
            self.slots_since_full = 0
        else:
            self.slots_since_full += 1
        self.current = tier
        self.stats[tier] += 1
        return tier

    # ------------------------------------------------------------------- step
    def step(self):
        """Run one mini-slot: select controller, produce schedule, execute, learn signals."""
        env = self.env
        prev_expected = (env.belief.expected_aoi(env.aoi.delta).copy()
                         if env.K_U > 0 else None)
        score = self._signals(prev_expected, env.aoi.delta)
        tier = self.select(score)
        t0 = time.perf_counter()
        if tier == "greedy":
            x, _ = greedy_schedule(env, self.q_net)
        elif tier == "beam":
            x, _ = self.sched_beam.schedule()
        else:
            x, _ = self.sched_full.schedule()
        plan_ms = (time.perf_counter() - t0) * 1e3
        a_raw = self.actor.act(env.ddpg_state(x), noise_std=0.0)
        m = env.execute(x, a_raw)
        self._last_util = float(m["utility"])
        self.util_ema = (self._last_util if self.util_ema is None
                         else self.ema_decay * self.util_ema + (1 - self.ema_decay) * self._last_util)
        m["manager"] = {"controller": tier, "score": float(score),
                        "plan_ms": float(plan_ms),
                        "belief_err": float(self.belief_err_ema),
                        "mix": dict(self.stats)}
        return m
