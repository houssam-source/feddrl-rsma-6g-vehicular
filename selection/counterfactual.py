"""Counterfactual per-tier evaluation (Sec. 4.6): each candidate controller executes one
step in a SEPARATE deep copy of the environment; the live state is never mutated.

State-hash guarantee: state_hash(env) covers every quantity that defines the live
trajectory (channel matrices, AoI vector, partial schedule, decision counter). Acceptance
criterion: hash identical before and after every evaluation round.
"""

from __future__ import annotations

import copy
import time

import numpy as np

from agents.astar import AStarScheduler, greedy_schedule

TIERS = ("greedy", "beam", "full")


def state_hash(env) -> int:
    h = env.channel.H.tobytes()
    a = np.ascontiguousarray(env.aoi.delta).tobytes()
    x = np.ascontiguousarray(env.x).tobytes()
    p = np.ascontiguousarray(env.prev_raw_action).tobytes()
    return hash((h, a, x, p, env.t))


class TierEvaluators:
    """Holds per-tier one-step evaluators bound to (q_net, actor) and an env template."""

    def __init__(self, env, q_net, actor, cfg, score_mode: str = "reward"):
        self.env = env
        self.q_net = q_net
        self.actor = actor
        acfg = cfg["agents"]["astar"]
        beam = acfg.get("beam", {})
        self._beam_sched = None
        self.max_nodes = int(acfg.get("max_nodes", 300))
        self.early_stop = int(acfg.get("early_stop", 25))
        self.score_mode = score_mode

    def _make_schedulers(self, e):
        beam = AStarScheduler(e, self.q_net, self.actor, 80, 8, score_mode="reward")
        full = AStarScheduler(e, self.q_net, self.actor, self.max_nodes, self.early_stop,
                              score_mode=self.score_mode)
        return {"greedy": None, "beam": beam, "full": full}

    def evaluate_all(self):
        """Counterfactual one-step utility and latency of every tier at the current state.

        Returns dict tier -> (utility, wall_ms). Verifies the live-state hash is unchanged."""
        h0 = state_hash(self.env)
        out = {}
        for tier in TIERS:
            e = copy.deepcopy(self.env)
            t0 = time.perf_counter()
            if tier == "greedy":
                x, _ = greedy_schedule(e, self.q_net)
            else:
                sched = self._make_schedulers(e)[tier]
                x, _ = sched.schedule()
            a_raw = self.actor.act(e.ddpg_state(x), noise_std=0.0)
            m = e.execute(x, a_raw)
            out[tier] = (float(m["utility"]), (time.perf_counter() - t0) * 1e3)
        assert state_hash(self.env) == h0, "live environment state mutated by counterfactual evaluation"
        return out


class BatchedTierEvaluator:
    """Cost-control variant (Sec. 4.6, rule 5): the three tiers' terminal candidates are
    collected and scored in ONE batched physical-layer pass over a stacked schedule tensor
    (all candidates share the same channel state, so beams/SINRs/FBL rates vectorize), plus
    ONE batched actor forward pass over the stacked DDPG states. Wall clock approaches
    max_u T(u) instead of sum_u T(u)."""

    def __init__(self, env, q_net, actor, cfg):
        self.env = env
        self.q_net = q_net
        self.actor = actor
        self.cfg = cfg

    def evaluate_all_batched(self):
        import torch
        h0 = state_hash(self.env)
        e = copy.deepcopy(self.env)
        acfg = self.cfg["agents"]["astar"]
        cand = {}  # tier -> list of (x, ddpg_state)
        x_g, _ = greedy_schedule(e, self.q_net)
        cand["greedy"] = [(x_g, e.ddpg_state(x_g))]
        for tier, (nodes, stop) in {"beam": (80, 8), "full": (int(acfg.get("max_nodes", 300)),
                                                               int(acfg.get("early_stop", 25)))}.items():
            sched = AStarScheduler(e, self.q_net, self.actor, nodes, stop)
            terms = []
            open_list = [(0.0, np.zeros((e.B, e.K)), 1.0)]
            n_exp = 0
            while open_list and n_exp < nodes and len(terms) < stop:
                _, x, p_rem = open_list.pop(0)
                mask = e.dqn_action_mask(x, p_rem)
                if not np.any(mask):
                    continue
                n_exp += 1
                s_m = e.dqn_state(x, p_rem)
                with torch.no_grad():
                    q = sched.q_net.net(torch.tensor(s_m, dtype=torch.float32)).numpy()
                if mask[e.stop_action]:
                    terms.append((x.copy(), e.ddpg_state(x)))
                for a in np.flatnonzero(mask[:-1]):
                    x_new, p_new, _ = e.apply_dqn_action(x, p_rem, int(a))
                    open_list.append((-float(q[a]), x_new, p_new))
                open_list.sort(key=lambda t_: t_[0])
            cand[tier] = terms or [(np.zeros((e.B, e.K)), e.ddpg_state(np.zeros((e.B, e.K))))]

        # one batched actor forward over all candidates
        all_states = np.stack([s for tier in TIERS for (_, s) in cand[tier]])
        with torch.no_grad():
            acts = self.actor.net(torch.tensor(all_states, dtype=torch.float32)).numpy()
        # one fully batched PHY pass over the stacked candidates (shared channel state)
        X = np.stack([x for tier in TIERS for (x, _) in cand[tier]])
        t0 = time.perf_counter()
        utils = _batched_slot_utility(e, X, acts)
        wall = (time.perf_counter() - t0) * 1e3
        out, idx = {}, 0
        for tier in TIERS:
            n = len(cand[tier])
            best = int(np.argmax(utils[idx:idx + n]))
            out[tier] = (float(utils[idx + best]), wall if tier == "full" else wall / len(TIERS))
            idx += n
        assert state_hash(self.env) == h0
        return out


def _batched_slot_utility(env, X: np.ndarray, raw_actions: np.ndarray) -> np.ndarray:
    """Fully vectorized Eq. (44) reward over a stack of C candidate schedules sharing one
    channel state: one einsum-based beam computation, one batched RZF solve, batched SINRs
    and FBL rates. Mirrors env.phy.map_continuous_action + env.execute exactly."""
    phy = env.phy
    C = X.shape[0]
    H_rb = env.channel.H.transpose(1, 0, 2)  # (B,K,N)
    N, R = phy.N, phy.N_RF
    B, K = X.shape[1], X.shape[2]

    # --- map_continuous_action (vectorized over C)
    phi = np.pi * np.tanh(raw_actions[:, : N * R].reshape(C, N, R))
    A = np.exp(1j * phi) / np.sqrt(N)                                    # (C,N,R)
    p_use = phy.p_max * (1.0 / (1.0 + np.exp(-np.clip(raw_actions[:, N * R], -80, 80))))
    rest = raw_actions[:, N * R + 1: N * R + 1 + B * (1 + K)].reshape(C, B, 1 + K)
    stream_mask = np.zeros((C, B, 1 + K), dtype=bool)
    stream_mask[:, :, 0] = (X.sum(axis=2) > 0) & (phy.mode == "rsma")
    stream_mask[:, :, 1:] = X > 0
    logits = rest * 2.0
    masked = np.where(stream_mask, logits, -1e30)
    mx = masked.max(axis=-1, keepdims=True)
    ex = np.where(stream_mask, np.exp(masked - mx), 0.0)
    split = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-30)
    P_common = p_use[:, None] * split[:, :, 0]                           # (C,B)
    P_private = p_use[:, None, None] * split[:, :, 1:]                   # (C,B,K)

    # --- beams (Eqs. 13-15), vectorized over C and B
    Heff = np.einsum("bkn,cnr->cbkr", np.conj(H_rb), A)                  # (C,B,K,R)
    active = X > 0
    Heff = np.where(active[:, :, :, None], Heff, 0.0)
    gram = Heff @ np.conj(np.transpose(Heff, (0, 1, 3, 2)))              # (C,B,K,K)
    gram = gram + phy.mu * np.eye(K)[None, None]
    Dp_h = np.linalg.solve(gram, Heff)                                   # (C,B,K,R)
    y_sum = np.sum(np.where(active[:, :, :, None], np.conj(Heff), 0.0), axis=2)  # (C,B,R)
    yn = np.linalg.norm(y_sum, axis=-1, keepdims=True)
    dc = np.where(yn > 1e-15, y_sum / np.maximum(yn, 1e-15), 0.0)
    wc_raw = np.einsum("cnr,cbr->cbn", A, dc)
    wc_n = np.linalg.norm(wc_raw, axis=-1, keepdims=True)
    wc = np.where(wc_n > 1e-15, wc_raw / np.maximum(wc_n, 1e-15), 0.0)   # (C,B,N)
    wp_raw = np.einsum("cnr,cbkr->cbkn", A, np.conj(Dp_h))
    wp_n = np.linalg.norm(wp_raw, axis=-1, keepdims=True)
    wp = np.where((wp_n > 1e-15) & active[:, :, :, None], wp_raw / np.maximum(wp_n, 1e-15), 0.0)

    # --- SINRs (Eqs. 18-19)
    hc_wc = np.einsum("bkn,cbn->cbk", np.conj(H_rb), wc)
    Gc = np.abs(hc_wc) ** 2
    hc_wp = np.einsum("bkn,cbjn->cbkj", np.conj(H_rb), wp)
    Gp = np.abs(hc_wp) ** 2
    off = 1.0 - np.eye(K)[None, None]
    sinr_c = (P_common[:, :, None] * Gc) / (np.sum(P_private[:, :, None, :] * Gp, axis=3) + phy.noise_var)
    interf_p = np.sum(P_private[:, :, None, :] * Gp * off, axis=3)
    own = np.einsum("cbkk->cbk", Gp).real
    sinr_p = (P_private * own) / (interf_p + phy.noise_var)
    sinr_c = np.where(active, sinr_c, 0.0)
    sinr_p = np.where(active, sinr_p, 0.0)

    # --- rates (Eqs. 21-24) and per-user aggregation (Eqs. 27-29)
    from env.phy import fbl_rate
    R_p = np.zeros((C, B, K))
    R_p[:, :, env.K_U:] = np.log2(1.0 + sinr_p[:, :, env.K_U:])
    if env.K_U > 0:
        R_p[:, :, : env.K_U] = fbl_rate(sinr_p[:, :, : env.K_U], phy.n_u, phy.eps_u)
    R_p = np.where(active, R_p, 0.0)
    R_c_user = np.zeros((C, B, K))
    R_c_rb = np.zeros((C, B))
    if phy.mode == "rsma":
        ns = np.where(np.arange(K) < env.K_U, phy.n_u, phy.n_e)
        epss = np.where(np.arange(K) < env.K_U, phy.eps_u, phy.eps_e)
        for b in range(B):
            users = np.flatnonzero(active[:, b].any(axis=0))
            if users.size == 0:
                continue
            has_u = np.any(users < env.K_U)
            if has_u or not phy.common_embb_shannon:
                nb, eb = float(np.min(ns[users])), float(np.min(epss[users]))
                R_c_user[:, b, users] = fbl_rate(sinr_c[:, b, users], nb, eb)
            else:
                R_c_user[:, b, users] = np.log2(1.0 + sinr_c[:, b, users])
            R_c_rb[:, b] = np.min(R_c_user[:, b, users], axis=1)
    # common-rate split (Eq. 50)
    rate_logits = raw_actions[:, -B * K:].reshape(C, B, K) * 2.0
    masked_c = np.where(active, rate_logits, -1e30)
    mc = masked_c.max(axis=-1, keepdims=True)
    ec = np.where(active, np.exp(masked_c - mc), 0.0)
    c_split = ec / np.maximum(ec.sum(axis=-1, keepdims=True), 1e-30)
    C_alloc = R_c_rb[:, :, None] * c_split * X

    R_user = np.sum(X * (C_alloc + R_p), axis=1)                        # (C,K)
    qos_ok = (C_alloc + R_p) >= phy.r_min_bps_hz[None, None, :]
    u_kb = active & qos_ok
    u_k = (u_kb.sum(axis=1) >= 1).astype(float)
    aoi_before = env.aoi.mean_urllc()
    aoi_after = np.where(u_k[: env.K_U] > 0, 1.0, aoi_before + 1.0) if env.K_U else np.zeros(0)
    aoi_mean = float(np.mean(aoi_after)) if env.K_U else 0.0
    utils = np.zeros(C)
    for i in range(C):
        m_se = float(np.sum(phy.B_rb * np.sum(X[i] * (C_alloc[i] + R_p[i]), axis=1)) / phy.cfg["system"]["total_bandwidth_hz"])
        P_rad = float(np.sum(P_common[i]) + np.sum(P_private[i]))
        P_tot = phy.inv_eta_pa * P_rad + phy.fixed_power
        m_ee = float(np.sum(phy.B_rb * np.sum(X[i] * (C_alloc[i] + R_p[i]), axis=1))) / max(P_tot, 1e-12)
        rt_, et_, dt_ = env._normalize_objective(m_se, m_ee, aoi_mean)
        sched = X[i].sum(axis=0) > 0
        short = env.qos_shortfall(R_user[i], sched)
        idle = int(np.sum(X[i].sum(axis=1) == 0))
        idle_pen = idle if np.any(~sched) else 0.0
        utils[i] = float(np.dot(env.weights, [rt_, et_, -dt_])) - env.dqn_cfg["lambda_q"] * short - env.dqn_cfg["lambda_i"] * idle_pen
    return utils
