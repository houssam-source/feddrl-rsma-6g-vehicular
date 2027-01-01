"""Phase-2+ block tests: temporal causality, PCA invariants, beam geometry,
AoI alignment, federation gating, config validation, engine smoke.
Torch-dependent tests skip cleanly where torch is absent (local laptop)."""
from __future__ import annotations

import unittest

import numpy as np

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


class TestPCA(unittest.TestCase):
    def test_fit_invariants(self):
        from awhs_unified.compression.pca_codec import PCACodec
        rng = np.random.default_rng(11)
        Xtr = rng.normal(0, 1, (400, 16)) @ rng.normal(0, 1, (16, 16))
        Xte = rng.normal(5, 1, (100, 16)) @ rng.normal(0, 1, (16, 16))
        codec = PCACodec(k=6).fit(Xtr).finalize()
        self.assertLess(float(np.max(np.abs(codec.W_.T @ codec.W_
                                             - np.eye(6)))), 1e-10)
        before = codec.W_.copy()
        with self.assertRaises(AssertionError):
            codec.fit(Xte)          # frozen: test data must never refit
        self.assertTrue(np.array_equal(codec.W_, before))
        z = codec.encode(Xte)
        Xc = Xte - codec.mean_
        self.assertLess(float(np.mean(np.linalg.norm(
            codec.decode(z) - Xte, axis=1)) /
            np.linalg.norm(Xc, axis=1).mean()), 0.9)

    def test_var_keep_and_quantization(self):
        from awhs_unified.compression.pca_codec import PCACodec
        rng = np.random.default_rng(12)
        X = rng.normal(0, 1, (300, 20))
        for vk in (0.8, 0.9, 0.95, 0.99):
            c = PCACodec(var_keep=vk).fit(X).finalize()
            self.assertGreaterEqual(float(c.evr_.sum()), vk - 1e-9)
            z = c.encode(X[:8])
            self.assertEqual(len(c.quantize(z, "float32")), 8 * c.k * 4)
            self.assertLessEqual(len(c.quantize(z, "float16")),
                                 len(c.quantize(z, "float32")))
            self.assertLess(len(c.quantize(z, "int8")),
                            len(c.quantize(z, "float32")))

    def test_baselines(self):
        from awhs_unified.compression.pca_codec import (PCACodec,
                                                        incremental_pca,
                                                        randomized_pca)
        rng = np.random.default_rng(13)
        X = rng.normal(0, 1, (500, 12))
        b = [X[i:i + 100] for i in range(0, 500, 100)]
        _, W_inc = incremental_pca(b, 4, 12)
        W_ran = randomized_pca(X, 4, seed=1)
        W_svd = PCACodec(k=4).fit(X).W_
        for W in (W_inc, W_ran):
            subspace = np.linalg.norm(
                np.linalg.qr(W)[0].T @ np.linalg.qr(W_svd)[0], "fro") / \
                np.sqrt(4)
            self.assertGreater(subspace, 0.9)


class TestBeam(unittest.TestCase):
    def test_rx_steering_beats_axis_and_omni_energy(self):
        from awhs_unified.coordination.beam_control import delivery_stats
        rng = np.random.default_rng(21)
        line_dir = np.array([1.0, 0.0, 0.0])
        line_cent = np.array([10.0, 50.0, 60.0])
        fp = np.array([50.0, 65.0, 1.5])          # off-axis fusion point
        b = delivery_stats("axis_broken", rng, 16, line_dir, line_cent, fp)
        r = delivery_stats("rx_steer", rng, 16, line_dir, line_cent, fp)
        o = delivery_stats("omni", rng, 16, line_dir, line_cent, fp)
        self.assertGreater(r["delivery_pct"], b["delivery_pct"] + 20)
        self.assertGreater(r["energy_j_total"], 0)
        self.assertGreater(o["energy_j_total"], r["energy_j_total"])


class TestAoI(unittest.TestCase):
    def test_monotonicity_and_alignment(self):
        from awhs_unified.temporal.time_align import (align_to_slots, aoi_table,
                                                      clock_skew)
        from awhs_unified.inputs.base import (MultiModalObservation, Telemetry)
        obs = {}
        for i, tgen in enumerate([5.0, 3.0, 4.5]):
            tel = Telemetry(np.zeros(3), np.zeros(3), 1.0, 1.0, t_gen=tgen)
            obs[i] = MultiModalObservation(node=i, slot=i, visual=None,
                                           rf=None, tel=tel, t_rx=10.0)
        ao = aoi_table(obs, now=10.0)
        self.assertEqual(ao[1], 7.0)            # oldest -> largest AoI
        self.assertGreater(ao[1], ao[0])
        skew, forged = clock_skew({
            0: MultiModalObservation(0, 0, None, None,
                                     Telemetry(np.zeros(3), np.zeros(3), 1, 1,
                                               t_gen=12.0), 10.0)}, 10.0)
        self.assertEqual(forged, [0])           # future clock flagged
        sl = align_to_slots([(0.5, "a"), (1.5, "b"), (1.2, "c")], 1.0)
        self.assertEqual(sl[1], "b")            # latest per slot wins


class TestFederation(unittest.TestCase):
    def test_gating_reduces_pushes(self):
        from awhs_unified.coordination.gated_federation import GatedFederation
        gf = GatedFederation(kl_eps=0.05, move_thresh=0.5)
        m0 = np.array([0.6, 0.1, 0.1, 0.2])
        c0 = np.zeros(2)
        pushes = sum(gf.should_push(1, m0, c0, r) for r in range(20))
        rep = gf.report(20)
        self.assertEqual(pushes, 1)             # static line: push once
        self.assertGreater(rep["push_reduction_pct"], 90)
        self.assertEqual(rep["decision_mismatch_pct"], 0)


class TestConfig(unittest.TestCase):
    def test_load_validate(self):
        from awhs_unified.config import load_cfg, validate_cfg
        cfg = load_cfg()
        self.assertEqual(cfg["fusion"]["quorum_tau"], 0.6)
        self.assertEqual(cfg["fusion"]["fingerprint_class_cap"], 0.25)
        bad = {"system": {}}
        with self.assertRaises(ValueError):
            validate_cfg(bad)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TestCausality(unittest.TestCase):
    def test_future_frame_zero_effect(self):
        """Strict causality: the hidden output AT step 6 must be bit-identical
        when the token at step 7 (the future) is perturbed. forward() returns
        only the LAST-step embedding, so we compare the full-sequence hidden
        states (return_all=True) at the pre-future positions."""
        from awhs_unified.temporal.transformer import TemporalEncoder
        torch.manual_seed(0)
        net = TemporalEncoder(24, 64, 4, 2, 8)
        net.eval()
        x = torch.randn(2, 8, 24)
        a = torch.rand(2, 8)
        st = torch.arange(8, dtype=torch.float32).expand(2, -1)
        ids = torch.zeros(2, dtype=torch.long)
        with torch.no_grad():
            _, _, _, hid1 = net(x, a, st, ids, ids, return_all=True)
            x2 = x.clone()
            x2[:, 7] += 100.0
            _, _, _, hid2 = net(x2, a, st, ids, ids, return_all=True)
            self.assertEqual(float((hid1[:, :7] - hid2[:, :7])
                                   .abs().max()), 0.0)
            # last position DOES see its own step (sanity: mask not inverted)
            self.assertGreater(float((hid1[:, 7] - hid2[:, 7])
                                     .abs().max()), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
