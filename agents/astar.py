"""A* inference-time scheduler for the FedDRL-RSMA Stage-1 RB assignment.

Greedy best-first search over the sequential masked scheduling tree (Eq. 45 of the paper):
priority f(n) = max masked DQN Q-value (learned heuristic), every popped stop-node is a
terminal candidate scored by the true Eq. (44) reward computed with the PHY (without
mutating the environment). Terminals can optionally be scored with the *belief-expected*
uRLLC AoI (SharedBelief), which keeps decision quality high under delayed/noisy success
feedback at no extra PHY cost.

Empirical reference (default scenario, seed 42, 640 slots, this repo):
greedy DQN 1.70 ms/slot, utility 0.366, AoI 1.67 slots; A* 29.6 ms/slot, utility 0.497,
AoI 1.00 slots.
"""

from __future__ import annotations

import time

import numpy as np
import torch


def _true_slot_reward(env, actor, x: np.ndarray, aoi_before: float, belief_expected: bool = bool):
    """Eq. (44) reward for candidate schedule x under the current env state, WITHOUT
    mutating the environment. Returns (reward, aoi_after_vector). belief_expected=True
    scores the AoI term with E[AoI(t+1)] from the shared belief."""
    s_ddpg = env.ddpg_state(x)
    a_raw = actor.act(s_ddpg, noise_std=0.0)
    mapped = env.map_action(a_raw)
    H_rb = env.channel.H.transpose(1, 0, 2)
    tx = env.phy.map_continuous_action(mapped, x, H_rb)
    m = env.phy.evaluate(H_rb, x, tx)
    if env.K_U > 0:
        if belief_expected:
            aoi_after = env.belief.expected_aoi(env.aoi.delta)
        else:
            aoi_after = np.where(m["u_k"][: env.K_U] > 0, 1.0, aoi_before + 1.0)
    else:
        aoi_after = np.zeros(0)
    aoi_mean = float(np.mean(aoi_after)) if env.K_U > 0 else 0.0
    r_t, e_t, d_t = env._normalize_objective(m["SE"], m["EE"], aoi_mean)
    utility = float(np.dot(env.weights, [r_t, e_t, -d_t]))
    shortfall = env.qos_shortfall(m["R_user"], m["sched"])
    idle_pen = m["n_idle_rb"] if bool(np.any(~m["sched"])) else 0.0
    return (utility - env.dqn_cfg["lambda_q"] * shortfall - env.dqn_cfg["lambda_i"] * idle_pen), aoi_after


def greedy_schedule(env, q_net, aoi_override: np.ndarray | None = None):
    """The paper's inference policy (masked greedy DQN rollout), optionally using a
    (possibly stale/predicted) AoI vector in place of the realized one."""
    t0 = time.perf_counter()
    x = np.zeros((env.B, env.K))
    p_rem = 1.0
    for _ in range(env.cfg["agents"]["dqn"]["max_sched_steps"]):
        mask = env.dqn_action_mask(x, p_rem)
        if not np.any(mask[:-1]):
            break
        s = env.dqn_state(x, p_rem)
        if aoi_override is not None:
            s = s.copy()
            s[16 + env.K : 16 + 2 * env.K] = np.minimum(aoi_override / env.aoi.delta_clip, 1.0)
        a = q_net.act(s, mask, eps=0.0)
        if a == env.stop_action:
            break
        x, p_rem, done = env.apply_dqn_action(x, p_rem, a)
        if done:
            break
    return x, (time.perf_counter() - t0) * 1e3


class AStarScheduler:
    """Belief-aware best-first scheduler over the Stage-1 assignment tree.

    score_mode: "reward" — terminals scored by the one-step Eq. (44) reward;
    "value"    — terminals scored r_44 + gamma * max_a' Q(s', a') (one-step lookahead
                 with the learned value bootstrap; the return-aware remedy for
                 freshness myopia — s' uses the terminal's realized AoI and an empty
                 next-slot schedule).
    """

    def __init__(self, env, q_net, actor, max_nodes: int = 300, early_stop: int = 25,
                 use_belief_scoring: bool = False, score_mode: str = "reward",
                 gamma: float | None = None):
        self.env = env
        self.q_net = q_net
        self.actor = actor
        self.max_nodes = int(max_nodes)
        self.early_stop = int(early_stop)
        self.use_belief_scoring = bool(use_belief_scoring)
        self.score_mode = score_mode
        self.gamma = float(gamma) if gamma is not None else float(env.dqn_cfg.get("gamma", 0.95))

    def schedule(self, aoi_override: np.ndarray | None = None, score_fn=None):
        """Returns (x, info) with x the chosen schedule and info = dict(nodes, wall_ms,
        belief_scoring). aoi_override substitutes the AoI block in states and terminal
        scoring (delayed-feedback operation). score_fn(env, actor, x) may replace the
        default Eq. (44) terminal reward (e.g., belief-expected scoring)."""
        env = self.env
        t0 = time.perf_counter()
        aoi_before = env.aoi.mean_urllc()
        obs = env.observe()
        head = np.concatenate([obs["z_csi"], obs["speeds"]])
        rmin = obs["rmin"]
        if aoi_override is not None:
            aoi_norm = np.minimum(aoi_override / env.aoi.delta_clip, 1.0)
        else:
            aoi_norm = obs["aoi"]

        def state_fast(x, p_rem):
            parts = [head, aoi_norm, rmin, x.ravel(), [p_rem]]
            if env.use_belief:
                parts.append(env.belief.vector(env))
            return np.concatenate(parts).astype(np.float32)

        open_list = [(0.0, 0, np.zeros((env.B, env.K)), 1.0)]
        best_r, best_x = -1e18, np.zeros((env.B, env.K))
        nodes = terminals = 0
        while open_list and nodes < self.max_nodes:
            _, _, x, p_rem = open_list.pop(0)
            mask = env.dqn_action_mask(x, p_rem)
            if not np.any(mask):
                continue
            nodes += 1
            with torch.no_grad():
                q = self.q_net.net(torch.tensor(state_fast(x, p_rem), dtype=torch.float32)).numpy()
            if mask[env.stop_action]:
                terminals += 1
                if score_fn is not None:
                    r = score_fn(env, self.actor, x)
                    aoi_after = None
                else:
                    r, aoi_after = _true_slot_reward(env, self.actor, x, aoi_before,
                                                     belief_expected=self.use_belief_scoring and aoi_override is None)
                if self.score_mode == "value" and aoi_after is not None:
                    delta_next = env.aoi.delta.copy()
                    if env.K_U > 0:
                        delta_next[: env.K_U] = aoi_after
                    nxt_aoi = np.minimum(delta_next / env.aoi.delta_clip, 1.0)
                    parts = [head, nxt_aoi, rmin, np.zeros(env.B * env.K), [1.0]]
                    if env.use_belief:
                        parts.append(env.belief.vector(env))
                    s_next = np.concatenate(parts).astype(np.float32)
                    mask_next = env.dqn_action_mask(np.zeros((env.B, env.K)), 1.0)
                    with torch.no_grad():
                        q_next = self.q_net.net(torch.tensor(s_next, dtype=torch.float32)).numpy()
                    if np.any(mask_next):
                        r = r + self.gamma * float(np.max(q_next[mask_next]))
                if r > best_r:
                    best_r, best_x = r, x.copy()
                if terminals >= self.early_stop:
                    break
            for a in np.flatnonzero(mask[:-1]):
                x_new, p_new, _ = env.apply_dqn_action(x, p_rem, int(a))
                open_list.append((-float(q[a]), nodes, x_new, p_new))
            open_list.sort(key=lambda t: t[0])
        info = {
            "nodes": nodes,
            "terminals": terminals,
            "wall_ms": (time.perf_counter() - t0) * 1e3,
            "belief_scoring": self.use_belief_scoring,
            "score_mode": self.score_mode,
        }
        return best_x, info
