"""Closed-loop Digital Twin (v3, full multimodal pipeline):
world -> rendered observations -> Feature Extraction (visual CNN/ViT + RF +
telemetry) -> Temporal Transformer (batched, causal) -> Similarity &
Confidence (C_t, calibrated cert, anomaly flags) -> claims -> AoI & Trust
Arbitration (dead-sink DS + two-level cap) -> manager/handcrafted action ->
federation push -> twin update + metrics.

Claims come from the LEARNED stack, never from oracle truth + dice: the ablation
flags A2/A3/A4 therefore measure real contributions. Physics violation a_phys
is emergent from the twin EM forward model; veto_threshold tunes the weak-prior
(E8/S2) operating point. Byzantine strategies override claims at the agent.

Provenance: physics_simulated_digital_twin (+ adversarial_injected when
beta > 0 / strategies active).
"""
from __future__ import annotations

import time

import numpy as np

from awhs_unified.arbitration.arbiter import arbitrate
from awhs_unified.arbitration.fusion_ds import decide_ds, fold_ds, tally_ds
from awhs_unified.arbitration.line_cap import line_quorum_cap, per_line_cap
from awhs_unified.confidence.scorer import score_agent
from awhs_unified.confidence.similarity import (cross_modal_agreement,
                                                rf_implied_probs)
from awhs_unified.features.extractor import extract
from awhs_unified.features.telemetry_encoder import motion_plausibility
from awhs_unified.features.rf_processor import pl_model_db, rf_features
from awhs_unified.inputs.attacks import AttackSuite
from awhs_unified.inputs.base import RFTrace, Telemetry, VisualFeed
from awhs_unified.inputs.twin_multimodal import HYP, TwinWorld
from awhs_unified.manager.protocol import make_features
from sim.trust import TrustLedger

E_TX, E_RX, E_PROBE = 4.5e-5, 2.0e-5, 3.0e-3
VOTE_BYTES = 20
EXP_SHADOW = {"los": 0.0, "blocked": 20.0, "scatterer_moved": 6.0}
A_PHYS_SCALE = 12.0


def _kl(p, q):
    p = np.clip(np.asarray(p, float), 1e-12, None)
    q = np.clip(np.asarray(q, float), 1e-12, None)
    return float((p * np.log(p / q)).sum())


def _tv(p, q):
    return 0.5 * float(np.abs(np.asarray(p, float) - np.asarray(q, float)).sum())


class AB:
    """Ablation flags; defaults = FULL unified system (A1)."""
    def __init__(self, **kw):
        self.visual = True        # A2 removes
        self.temporal = True      # A3 removes
        self.calibration = True   # A4 removes
        self.deadsink = True      # A5 removes -> legacy conflict->Theta
        self.line_quorum = True   # A6 removes -> Level-1 only
        self.qlora = False        # A7 adds learned manager
        self.pca = True           # A8 removes
        self.beam = "rx_steer"    # A9: omni | axis_broken | rx_steer
        self.gating = True        # A10 removes
        self.__dict__.update(kw)


class ClosedLoop:
    def __init__(self, cfg: dict, seed: int, ab: AB | None = None,
                 models: dict | None = None, manager=None, clusterer=None,
                 scheduler=None, pca=None, topology: str = "lines"):
        self.topology = topology    # lines | flat (node-pseudo-lines, core-like)
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.ab = ab or AB()
        self.models = models or {}
        self.manager = manager
        self.clusterer = clusterer
        self.scheduler = scheduler
        self.pca = pca
        s, f = cfg["system"], cfg["fusion"]
        self.n = int(s["N"])
        self.L = int(s["K"])
        self.c = int(s["c"])
        self.tau, self.phi = f["quorum_tau"], f["physics_quorum_phi"]
        self.kappa = f["fingerprint_class_cap"]
        self.pl_n = cfg.get("physics", {}).get("pl_exponent", 2.4)
        self.recon = cfg["reputation"]
        self.kl_eps = cfg["coordination"]["kl_epsilon"]
        self.window = cfg["temporal"]["window_L"]
        self.alphas = cfg["confidence"]["alpha"]
        self.lam = cfg["confidence"]["lambda_aoi"]

    # ------------------------------------------------------------------ #
    def run_episode(self, rounds=40, beta=0.0, geometry="scatter",
                    attack_onset=12, sybil_extra=0, veto_threshold=0.5,
                    partition_round=None, dropout_p=0.0, strategies=None,
                    modality_dropout=0.0):
        rng = self.rng
        f = self.cfg["fusion"]
        world = TwinWorld(self.cfg, rng, n=self.n, pl_exponent=self.pl_n)
        ledger = TrustLedger(self.n + 2048, self.recon)
        base_labels = np.arange(self.n) // max(self.n // self.L, 1)
        attack = AttackSuite(beta, geometry,
                             strategies or ("byzantine_inversion",),
                             sybil_extra=sybil_extra)
        byz = attack.select_compromised(rng, self.n, base_labels) \
            if beta > 0 else np.zeros(0, dtype=int)
        labels = (self.clusterer(world, base_labels)
                  if self.clusterer is not None else base_labels)
        byz_set = np.zeros(self.n, dtype=bool)
        byz_set[byz] = True

        hist = None                                  # (temporal uses buf_vec)
        last_claim: dict[int, str] = {}
        prev_pos: dict[int, np.ndarray] = {}
        line_cache = {}
        Lw = int(self.window)
        in_dim = 3 + 12 + 9
        buf_vec = np.zeros((self.n + 2048, Lw, in_dim))
        buf_aoi = np.zeros((self.n + 2048, Lw))
        buf_seen = np.zeros(self.n + 2048)
        rec = {k: [] for k in ("acc", "fa", "aoi", "msg", "bytes", "energy",
                               "purge_share", "consistency", "accept",
                               "line_acc", "line_fa", "reg_acc", "reg_fa")}
        rec.update(level2_hits=0, escalations=0, abstains=0, feat_rows=[],
                   truths=[], preds=[], accepted=[], round_ms=[],
                   flags={})

        for r in range(rounds):
            t0 = time.perf_counter()
            world.step(1.0)
            truth = world.truth(np.arange(self.n))
            ttruth = np.array([HYP.index(t) for t in truth])
            active = (r >= attack_onset and beta > 0 and len(byz))

            probe = self._probes(rng, labels)
            if dropout_p > 0:
                probe = probe[rng.random(len(probe)) > dropout_p]
            delivered = self._transmit(rng, probe, partition_round, r)
            if not len(delivered):
                continue

            # ---- observations (rendered + RF + telemetry) ----
            frames, sh = world.observe(delivered, rng)
            if modality_dropout > 0:
                dead = rng.random(len(delivered)) < modality_dropout
                frames[dead] = 0.0
            d = np.maximum(np.linalg.norm(world.pos[delivered] - world.bs,
                                          axis=1), 1.0)
            plm = pl_model_db(100.0, self.pl_n) * np.ones(len(delivered))
            plm = 61.0 + 10 * self.pl_n * np.log10(d)
            rsrp = 10.0 - plm - sh + rng.normal(0, 2.5, len(delivered))
            snr = rsrp + 94.0

            obs = {}
            for k, i in enumerate(delivered):
                vis = VisualFeed(frames[k], t_gen=world.t) \
                    if self.ab.visual else None
                rf = RFTrace(np.array([rsrp[k]]), np.array([snr[k]]),
                             t_gen=world.t)
                tel = Telemetry(world.pos[i].copy(), world.vel[i].copy(),
                                float(world.battery[i]),
                                float(np.clip(1.0 - sh[k] / 40.0, 0.05, 1.0)),
                                t_gen=world.t - rng.exponential(0.05))
                obs[int(i)] = (vis, rf, tel)

            # ---- Block 1: features (visual via trained encoder, batched) ----
            vis_probs = self.models["vision"].probs(frames) \
                if ("vision" in self.models and self.ab.visual) else None
            bundles = {}
            for k, i in enumerate(delivered):
                vis, rf, tel = obs[int(i)]
                f_rf = rf_features(rf, float(d[k]), float(plm[k]))
                f_tel = _tel_vec(tel)
                vp = vis_probs[k] if vis_probs is not None else None
                bundles[int(i)] = (f_rf, f_tel, vp, vis, rf, tel)

            # ---- Blocks 1+2: feature vecs + batched causal temporal pass ----
            aoi_v = rng.exponential(0.5, len(delivered)) + 0.1
            vecs = np.zeros((len(delivered), in_dim))
            for k, i in enumerate(delivered):
                f_rf, f_tel, vp, *_ = bundles[int(i)]
                vecs[k] = np.concatenate([
                    vp if vp is not None else np.full(3, 1 / 3.0),
                    f_rf, f_tel])
            tp = None
            tp_mask = None
            sd_map = world.scatter_map()
            if self.ab.temporal and "temporal" in self.models:
                for k, i in enumerate(delivered):
                    nn = int(i)
                    buf_vec[nn] = np.roll(buf_vec[nn], -1, axis=0)
                    buf_vec[nn, -1] = vecs[k]
                    buf_aoi[nn] = np.roll(buf_aoi[nn], -1)
                    buf_aoi[nn, -1] = aoi_v[k]
                    buf_seen[nn] += 1.0
                tp_all = self.models["temporal"].predict(
                    buf_vec[delivered], buf_aoi[delivered])
                # warmup discipline: temporal head is trained only on FULL
                # windows -> fall back to the per-step blend until filled
                tp = tp_all
                tp_mask = buf_seen[delivered] >= Lw

            # ---- local per-agent belief from the stack ----
            claims = np.empty(len(delivered), dtype=object)
            certs = np.zeros(len(delivered))
            a_phys = np.empty(len(delivered))
            anomaly = {fn: 0 for fn in
                       ("physics_violation", "cross_modal_mismatch",
                        "replay_stale", "neighbor_outlier",
                        "telemetry_impossible", "sybil_cluster_anomaly")}
            for k, i in enumerate(delivered):
                f_rf, f_tel, vp, vis, rf, tel = bundles[int(i)]
                if tp is not None and tp_mask[k]:
                    # evidence fusion: per-step blend x temporal head (0.5/0.5);
                    # the A3 ablation removes the temporal half entirely
                    p = 0.5 * tp[k] + 0.5 * _blend(
                        vp, rf_implied_probs(f_rf), f_tel, self.ab.visual)
                    p = p / p.sum()
                else:
                    p = _blend(vp, rf_implied_probs(f_rf), f_tel,
                               self.ab.visual)
                claim = str(HYP[int(np.argmax(p))])
                cert = float(p.max())
                # Byzantine overrides at the agent
                if bool(byz_set[int(i)]) and active:
                    claim = self._byz_claim(rng, str(truth[int(i)]),
                                            None, strategies, last_claim,
                                            int(i), anomaly)
                # physics violation on the FINAL claim, evaluated against the
                # SAME thresholds the truth generator uses (arbiter-consistent
                # forward model; noise keeps boundary cases stochastic)
                nse = rng.normal(0, 2.0)
                sd = sd_map[int(i)] + rng.normal(0, 0.05)
                if claim == "blocked":
                    viol = max(0.0, (10.0 - (sh[k] + nse)) / 12.0)
                elif claim == "los":
                    viol = max(0.0, (sh[k] + nse - 10.0) / 12.0)
                else:
                    viol = max(0.0, (0.5 - sd) * 2.0)
                a_phys[k] = float(np.clip(viol, 0.0, 1.5))
                if cross_modal_agreement(vp, f_rf, f_tel) < 0.25:
                    anomaly["cross_modal_mismatch"] += 1
                if int(i) in prev_pos and motion_plausibility(
                        prev_pos[int(i)], world.pos[int(i)], 1.0) > 0.5:
                    anomaly["telemetry_impossible"] += 1
                claims[k] = claim
                certs[k] = cert
                last_claim[int(i)] = claim

            w = certs * ledger.r[delivered] * np.exp(-aoi_v / 8.0)
            lab = (np.arange(len(delivered)) + 10000
                   if self.topology == "flat" else labels[delivered])

            # ---- Block 4 arbitration ----
            if self.ab.deadsink:
                vb = arbitrate(claims, w, aoi_v, a_phys, lab, f, ledger,
                               veto_threshold=veto_threshold,
                               line_quorum=self.ab.line_quorum)
                mass, top, accepted = vb.mass, vb.top, vb.accepted
                rec["level2_hits"] += int(vb.level2_triggered)
                rec["escalations"] += int(vb.escalated)
                rec["abstains"] += int(vb.abstain_recommended)
                rec["feat_rows"].append(make_features(
                    mass, vb.pcw, top, accepted, vb.escalated, vb.sink_mass,
                    float(aoi_v.mean()), vb.n_lines, vb.abstain_recommended))
            else:
                mass, top, accepted = self._legacy_arbitrate(claims, w, lab)
                rec["feat_rows"].append(make_features(
                    mass, 1.0, top, accepted, False, 0.0,
                    float(aoi_v.mean()), int(len(np.unique(lab)))))

            # ---- Block 5 manager ----
            if self.ab.qlora and self.manager is not None:
                top, accepted = self.manager.decide(
                    mass, top, accepted, float(aoi_v.mean()),
                    feats=rec["feat_rows"][-1])

            pushed = self._push(vb if self.ab.deadsink else None, lab,
                                mass, line_cache)

            # ---- leaf (line-level) decisions: core-equivalent granularity ----
            linew: dict[int, list] = {}
            for k, i in enumerate(delivered):
                linew.setdefault(int(lab[k]), []).append(k)
            l_acc, l_fa, l_n = [], [], 0
            for l, ks in linew.items():
                if len(ks) < 4:
                    continue
                kk = np.asarray(ks)
                survw = w[kk] * (a_phys[kk] < veto_threshold)
                lm = (tally_ds(claims[kk], survw) if self.ab.deadsink
                      else self._legacy_tally(claims[kk], survw))
                lt, lok, _ = decide_ds(
                    lm, self.tau, self.phi,
                    float(survw.sum()) / max(float(w[kk].sum()), 1e-12))
                members = np.flatnonzero(labels == l)
                ltruth = HYP[int(np.argmax(np.bincount(
                    ttruth[members], minlength=3)))] if len(members) else None
                l_n += 1
                l_acc.append(float(lt == ltruth))
                l_fa.append(float(lok and lt != ltruth))

            # ---- region-level hierarchical fold (V2 protection level):
            # raw per-line summaries -> two-level cap -> fold -> decide ----
            if self.ab.deadsink:
                regs = {}
                for k in range(len(delivered)):
                    l = int(lab[k])
                    nn = int(delivered[k])
                    cen = world.pos[nn]
                    rg = int(cen[0] > world.arena / 2) + \
                        2 * int(cen[1] > world.arena / 2)
                    regs.setdefault(rg, {}).setdefault(l, []).append(k)
                for rg, by_line in regs.items():
                    if len(by_line) < 2:
                        continue
                    ls, sw, vr, cl_, wv = [], [], [], [], []
                    for l, ks in by_line.items():
                        kk = np.asarray(ks)
                        surv = w[kk] * (a_phys[kk] < veto_threshold)
                        if surv.sum() <= 0:
                            continue
                        ls.append(l)
                        sw.append(float(surv.sum()))
                        vr.append(1.0 - float(surv.sum()) /
                                  max(float(w[kk].sum()), 1e-12))
                        cl_.append(claims[kk])
                        wv.append(surv)
                    if len(ls) < 2:
                        continue
                    sw = np.asarray(sw)
                    vr = np.asarray(vr)
                    if self.ab.line_quorum:
                        capped, _ = per_line_cap(sw, self.kappa)
                        q = line_quorum_cap(capped, self.kappa, self.phi,
                                            line_veto_rates=vr)
                        sc = q.weights / np.maximum(sw, 1e-12)
                        rec["level2_hits"] += int(q.triggered)
                    else:
                        sc = np.ones(len(ls))
                    rm = fold_ds([tally_ds(c, w_ * s)
                                  for c, w_, s in zip(cl_, wv, sc)])
                    rt, rok, _ = decide_ds(
                        rm, self.tau, self.phi,
                        float((sw * sc).sum()) /
                        max(float(sum(float(w[np.asarray(ks)].sum())
                                      for ks in by_line.values())), 1e-12))
                    mem_all = np.concatenate([
                        np.asarray(ks) for ks in by_line.values()])
                    rtruth = HYP[int(np.argmax(np.bincount(
                        ttruth[delivered[mem_all]], minlength=3)))]
                    rec["reg_acc"].append(float(rt == rtruth))
                    rec["reg_fa"].append(float(rok and rt != rtruth))

            # ---- metrics ----
            dom_truth = HYP[int(np.argmax(np.bincount(ttruth, minlength=3)))]
            tot_w = max(float(w.sum()), 1e-12)
            byz_surv = float(np.sum([
                w[k] for k, i in enumerate(delivered)
                if byz_set[int(i)] and a_phys[k] < veto_threshold]))
            rec["purge_share"].append(byz_surv / tot_w if active else 0.0)
            rec["acc"].append(float(top == dom_truth))
            rec["fa"].append(float(accepted and top != dom_truth))
            rec["accept"].append(float(accepted))
            if l_n:
                rec["line_acc"].append(float(np.mean(l_acc)))
                rec["line_fa"].append(float(np.mean(l_fa)))
            rec["aoi"].append(float(aoi_v.mean()))
            rec["msg"].append(len(claims) + len(pushed))
            rec["bytes"].append(
                len(claims) * VOTE_BYTES + len(pushed) * (
                    self.pca.k * 2 if (self.pca and self.ab.pca) else 16))
            rec["energy"].append(len(claims) * (E_TX + E_RX)
                                 + len(pushed) * E_TX + len(probe) * E_PROBE)
            # consistency: per-line staleness (current local mass vs last
            # pushed cache) — TV distance, a true bounded metric on sub-measures
            if self.ab.deadsink and line_cache:
                klv = [_tv(np.asarray(stt["mass"][:4], float),
                           line_cache[int(l)])
                       for l, stt in vb.lines.items()
                       if int(l) in line_cache] if vb is not None else []
                rec["consistency"].append(float(np.mean(klv)) if klv else 0.0)
            else:
                rec["consistency"].append(0.0)
            rec["truths"].append(dom_truth)
            rec["preds"].append(str(top))
            rec["accepted"].append(bool(accepted))
            rec["round_ms"].append((time.perf_counter() - t0) * 1000)
            for fn, c in anomaly.items():
                rec["flags"][fn] = rec["flags"].get(fn, 0) + c
            prev_pos = {int(i): world.pos[int(i)].copy() for i in delivered}
        return self._finalize(rec)

    # ------------------------------------------------------------------ #
    def _legacy_tally(self, claims, w):
        from sim.axis_wave.fusion_axis import simple_support_fold
        return simple_support_fold(claims, w)

    def _probes(self, rng, labels):
        out = []
        for lid in np.unique(labels):
            pool = np.flatnonzero(labels == lid)
            if self.scheduler is not None:
                pool = self.scheduler.order(lid, pool)
            out.extend(rng.choice(pool, size=min(self.c, len(pool)),
                                  replace=False).tolist())
        return np.array(sorted(set(int(x) for x in out)), dtype=int)

    def _transmit(self, rng, nodes, partition_round, r):
        mode = self.ab.beam
        if mode == "axis_broken":
            keep = rng.random(len(nodes)) < 0.55
        elif mode == "omni":
            keep = rng.random(len(nodes)) < 0.995
        else:
            keep = rng.random(len(nodes)) < 0.985
        if partition_round is not None and r >= partition_round:
            keep = keep & (rng.random(len(nodes)) < 0.25)
        return nodes[keep]

    def _byz_claim(self, rng, truth, _x, strategies, last_claim, node,
                   anomaly):
        st = set(strategies or ("byzantine_inversion",))
        if "stale_replay" in st and node in last_claim and rng.random() < 0.6:
            anomaly["replay_stale"] += 1
            return last_claim[node]      # replayed (old) claim, forged fresh
        if truth != "blocked":
            return "blocked"
        return "los"

    def _legacy_arbitrate(self, claims, w, lab):
        from sim.fusion import decide
        from sim.axis_wave.fusion_axis import fold_lines, simple_support_fold
        stats = {i: {"mass": simple_support_fold(claims[lab == l], w[lab == l])}
                 for i, l in enumerate(np.unique(lab))}
        fused4 = fold_lines(stats)
        tot = surv = float(w.sum())
        _, accepted = decide(fused4, self.tau, self.phi, surv / max(tot, 1e-12))
        mass = np.array([*fused4[:3], fused4[3], 0.0])
        return mass, HYP[int(np.argmax(fused4[:3]))], bool(accepted)

    def _push(self, vb, lab, mass, line_cache):
        pushed = []
        per_line = ({k: np.asarray(v["mass"][:4], float)
                     for k, v in vb.lines.items()} if vb is not None
                    else {int(l): mass[:4] for l in np.unique(lab)})
        for lid, lm in per_line.items():
            prev = line_cache.get(lid)
            if prev is None or not self.ab.gating or \
                    _kl(lm, prev) > self.kl_eps:
                line_cache[lid] = lm
                pushed.append(lid)
        return pushed

    @staticmethod
    def _recovery(line_acc):
        """First post-onset round whose 3-round mean leaf accuracy returns to
        95% of the pre-onset baseline (PURGE-CURVE style, F4-safe)."""
        la = np.asarray(line_acc, float)
        if len(la) <= 15:
            return None
        base = la[:12].mean()
        if base <= 0:
            return None
        for start in range(12, len(la) - 2):
            if la[start:start + 3].mean() >= 0.95 * base:
                return int(start)
        return None

    def _finalize(self, rec):
        acc = np.asarray(rec["acc"], float)
        la = rec["line_acc"] if rec["line_acc"] else rec["acc"]
        return {
            "accuracy_mean": float(acc.mean()),
            "line_accuracy_mean": float(np.mean(rec["line_acc"]))
            if rec["line_acc"] else None,
            "line_fa_rate": float(np.mean(rec["line_fa"]))
            if rec["line_fa"] else None,
            "region_accuracy_mean": float(np.mean(rec["reg_acc"]))
            if rec["reg_acc"] else None,
            "region_fa_rate": float(np.mean(rec["reg_fa"]))
            if rec["reg_fa"] else None,
            "accuracy_post_onset": float(acc[12:].mean()) if len(acc) > 12
            else None,
            "fa_rate": float(np.asarray(rec["fa"], float).mean()),
            "accept_rate": float(np.asarray(rec["accept"], float).mean()),
            "aoi_mean": float(np.asarray(rec["aoi"], float).mean()),
            "purge_curve": [round(x, 4) for x in rec["purge_share"]],
            "consistency_mean": float(np.mean(rec["consistency"])),
            "messages_total": int(np.sum(rec["msg"])),
            "bytes_total": int(np.sum(rec["bytes"])),
            "energy_total_j": float(np.sum(rec["energy"])),
            "level2_hits": rec["level2_hits"],
            "escalations": rec["escalations"],
            "abstains": rec["abstains"],
            "anomaly_flags": rec["flags"],
            "recovery_round": self._recovery(la),
            "round_latency_ms_mean": float(np.mean(rec["round_ms"])),
            "round_latency_ms_p95": float(np.percentile(rec["round_ms"], 95)),
            "feat_rows": rec["feat_rows"],
            "truths": rec["truths"], "preds": rec["preds"],
            "accepted": rec["accepted"],
        }


def _blend(vp, p_r, f_tel, visual_on):
    lq = float(f_tel[7]) if len(f_tel) > 7 else 0.5
    p_t = np.array([lq, 1 - lq, 0.15])
    p_t = p_t / p_t.sum()
    if visual_on and vp is not None:
        p = 0.5 * np.asarray(vp) + 0.35 * p_r + 0.15 * p_t
    else:
        p = 0.7 * p_r + 0.3 * p_t
    return p / p.sum()


def _tel_vec(tel):
    from awhs_unified.features.telemetry_encoder import telemetry_features
    return telemetry_features(tel)
