"""Phase-1 invariant suite (stdlib unittest; pytest absent on HPC node).

Covers the two structural defects found by the Phase-1 AWHS battery:
  V1: fusion associativity  -> dead-sink operator must close the gate < 1e-12,
      and the LEGACY conflict->Theta operator must still FAIL it (locks the
      published finding in as a regression test).
  V2: line-cap exploit      -> Level-2 line-quorum cap (weight-saturation arm +
      veto-dominated arm) must bound the clamped group at kappa * W under
      worst-case single- and multi-line seizure.
Plus: dual-quorum safety (Thm-1 analogue), determinism, and edge cases.
"""
from __future__ import annotations

import unittest

import numpy as np

from awhs_unified.arbitration.fusion_ds import (
    N5, SINK, THETA, VACUOUS_DS,
    combine_conjunctive_ds, decide_ds, discount_ds, fold_ds,
    simple_support_fold_ds, tally_ds,
)
from awhs_unified.arbitration.line_cap import line_quorum_cap, per_line_cap
from sim.fusion import combine_conjunctive  # legacy 4-slot operator (read-only)
from sim.axis_wave.fusion_axis import fold_lines, simple_support_fold  # legacy path


def rand_mass(rng: np.random.Generator) -> np.ndarray:
    x = rng.random(N5) ** 2
    return x / x.sum()


def random_vote_set(rng, n_max=24):
    n = int(rng.integers(1, n_max + 1))
    claims = rng.integers(0, 3, size=n)
    weights = rng.random(n)
    return claims, weights


class TestDeadSinkOperator(unittest.TestCase):
    def test_associativity_5000(self):
        rng = np.random.default_rng(20270101)
        worst = 0.0
        for _ in range(5000):
            a, b, c = rand_mass(rng), rand_mass(rng), rand_mass(rng)
            lhs = combine_conjunctive_ds(combine_conjunctive_ds(a, b), c)
            rhs = combine_conjunctive_ds(a, combine_conjunctive_ds(b, c))
            worst = max(worst, float(np.max(np.abs(lhs - rhs))))
        self.assertLess(worst, 1e-12)

    def test_commutativity_5000(self):
        rng = np.random.default_rng(20270102)
        worst = 0.0
        for _ in range(5000):
            a, b = rand_mass(rng), rand_mass(rng)
            worst = max(worst,
                        float(np.max(np.abs(combine_conjunctive_ds(a, b)
                                           - combine_conjunctive_ds(b, a)))))
        self.assertLess(worst, 1e-12)

    def test_identity_and_absorbing(self):
        rng = np.random.default_rng(20270103)
        pure_sink = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        for _ in range(200):
            a = rand_mass(rng)
            self.assertLess(np.max(np.abs(combine_conjunctive_ds(a, VACUOUS_DS) - a)),
                            1e-12)
            self.assertTrue(np.allclose(combine_conjunctive_ds(a, pure_sink),
                                        pure_sink, atol=1e-12))

    def test_total_mass_and_sink_monotone(self):
        rng = np.random.default_rng(20270104)
        for _ in range(500):
            a, b = rand_mass(rng), rand_mass(rng)
            m = combine_conjunctive_ds(a, b)
            self.assertAlmostEqual(float(m.sum()), 1.0, places=12)
            self.assertGreaterEqual(m[SINK], a[SINK] - 1e-15)
            self.assertGreaterEqual(m[SINK], b[SINK] - 1e-15)

    def test_discount_matches_core_on_onehot_votes(self):
        rng = np.random.default_rng(20270105)
        for _ in range(300):
            c = int(rng.integers(0, 3))
            w = float(rng.random())
            onehot = np.zeros(N5)
            onehot[c] = 1.0
            got = discount_ds(onehot, w)
            self.assertAlmostEqual(float(got[c]), w, places=12)
            self.assertAlmostEqual(float(got[THETA]), 1.0 - w, places=12)
            self.assertAlmostEqual(float(got[SINK]), 0.0, places=12)

    def test_closed_form_matches_iterative(self):
        rng = np.random.default_rng(20270106)
        worst = 0.0
        for _ in range(1000):
            claims, weights = random_vote_set(rng)
            fast = simple_support_fold_ds(claims, weights)
            slow = fold_ds([discount_ds(np.eye(N5)[c], w)
                            for c, w in zip(claims, weights)])
            worst = max(worst, float(np.max(np.abs(fast - slow))))
        self.assertLess(worst, 1e-12)

    def test_edge_cases(self):
        empty = tally_ds(np.array([], dtype=int), np.array([]))
        self.assertTrue(np.allclose(empty, VACUOUS_DS))
        # all vetoed -> vacuous
        claims, weights = random_vote_set(np.random.default_rng(7))
        veto_all = np.ones(len(claims), dtype=bool)
        self.assertTrue(np.allclose(tally_ds(claims, weights, veto_all), VACUOUS_DS,
                                    atol=1e-12))
        # single pure contradictory votes -> full sink
        m = tally_ds(np.array([0, 1]), np.array([1.0, 1.0]))
        self.assertAlmostEqual(float(m[SINK]), 1.0, places=12)
        # pure claim wins outright
        m = tally_ds(np.array([0, 0, 0]), np.array([1.0, 1.0, 1.0]))
        self.assertAlmostEqual(float(m[0]), 1.0, places=12)


class TestHierarchicalIdentity(unittest.TestCase):
    """The V1 gate: hierarchical line folding == flat fusion."""

    def _partition(self, rng, n):
        lines = np.arange(n)
        rng.shuffle(lines)
        k = int(rng.integers(1, max(2, min(9, n))))
        labels = np.zeros(n, dtype=int)
        for i, node in enumerate(lines):
            labels[node] = i % k
        return labels

    def test_ds_hier_flat_identity(self):
        rng = np.random.default_rng(20270110)
        worst = 0.0
        for _ in range(300):
            claims, weights = random_vote_set(rng, n_max=64)
            labels = self._partition(rng, len(claims))
            hier = fold_ds([tally_ds(claims[labels == l], weights[labels == l])
                            for l in np.unique(labels)])
            flat = tally_ds(claims, weights)
            worst = max(worst, float(np.max(np.abs(hier - flat))))
        self.assertLess(worst, 1e-12)

    def test_legacy_operator_still_breaks_v1(self):
        """Regression-lock of the published structural finding: the repo's
        conflict->Theta operator (as used by sim/axis_wave/fold_lines) must
        still show hierarchy != flat in the contradictory-claim regime."""
        rng = np.random.default_rng(20270111)
        worst = 0.0
        for _ in range(300):
            # force contradictory claims (Byzantine regime)
            n = int(rng.integers(6, 33))
            claims = rng.integers(0, 2, size=n)
            weights = rng.random(n) * 0.9 + 0.1
            labels = self._partition(rng, n)
            line_masses = [simple_support_fold(claims[labels == l],
                                               weights[labels == l])
                           for l in np.unique(labels)]
            hier = fold_lines({i: {"mass": m} for i, m in enumerate(line_masses)})
            flat = simple_support_fold(claims, weights)
            worst = max(worst, float(np.max(np.abs(hier - flat))))
        self.assertGreater(worst, 1e-3)  # v1.json measured 5.267e-01


class TestDualQuorumSafety(unittest.TestCase):
    def test_pcw_below_phi_never_accepts(self):
        rng = np.random.default_rng(20270120)
        tau, phi = 0.6, 0.4
        for _ in range(200):
            claims, weights = random_vote_set(rng, n_max=40)
            vetoed = rng.random(len(claims)) < rng.uniform(0.4, 0.9)
            surv = np.where(vetoed, 0.0, weights).sum()
            tot = weights.sum()
            pcw = surv / max(tot, 1e-12)
            mass = tally_ds(claims, weights, vetoed)
            top, accepted, _ = decide_ds(mass, tau, phi, pcw)
            if pcw < phi:
                self.assertFalse(accepted,
                                 f"safety violated: pcw={pcw:.3f} < phi={phi}")
            if accepted:
                self.assertGreaterEqual(float(mass[int(np.argmax(mass[:3]))]), tau)

    def test_escalation_signal(self):
        tau, phi = 0.6, 0.4
        m = tally_ds(np.array([0, 1, 0, 1]), np.array([0.8, 0.8, 0.8, 0.8]))
        top, accepted, escalated = decide_ds(m, tau, phi, pcw=1.0, sink_escalate=0.15)
        self.assertTrue(bool(m[SINK] > 0.0))
        self.assertTrue(escalated or not accepted)


class TestTwoLevelCap(unittest.TestCase):
    def test_level1_bound(self):
        rng = np.random.default_rng(20270130)
        kappa = 0.25
        for _ in range(200):
            w = rng.random(int(rng.integers(2, 17))) * rng.uniform(0.1, 2.0)
            capped, _ = per_line_cap(w, kappa)
            self.assertLessEqual(float(capped.max()), kappa * float(w.sum()) + 1e-12)
            self.assertLessEqual(float(capped.sum()), float(w.sum()) + 1e-12)

    def test_weight_saturation_misses_multiline_capture(self):
        """Locks the DESIGN NOTE: the brief's literal 'lines at the kappa
        ceiling' trigger is unobservable for a diluted multi-line seizure --
        6 attacker lines carrying 0.4*W total hold 0.0667*W each << 0.25*W, so
        no line ever saturates and a weight-only Level-2 is inert."""
        L, kappa, phi = 10, 0.25, 0.4
        w = np.concatenate([np.full(6, 0.4 / 6), np.full(4, 0.6 / 4)])
        res = line_quorum_cap(w, kappa, phi)  # no veto rates -> weight-only
        self.assertFalse(res.triggered)
        self.assertEqual(res.n_saturated, 0)
        self.assertTrue(np.allclose(res.weights, w))

    def test_level2_veto_dominated_multiline_capture(self):
        """V2 worst case WITH the arbiter's veto-rate observable: 4 captured
        lines (veto ~0.95) clamped as ONE class to kappa*W; honest lines
        untouched; abstain fires when honest share cannot sustain phi."""
        kappa, phi = 0.25, 0.4
        w0 = np.concatenate([np.full(4, 10.0), np.full(6, 0.075)])
        veto = np.concatenate([np.full(4, 0.95), np.full(6, 0.02)])
        capped1, _ = per_line_cap(w0, kappa)
        res = line_quorum_cap(capped1, kappa, phi, line_veto_rates=veto)
        self.assertTrue(res.triggered)
        self.assertEqual(res.n_saturated, 4)
        self.assertLessEqual(float(res.weights[res.saturated].sum()),
                             res.budget + 1e-9)
        self.assertTrue(np.allclose(res.weights[~res.saturated],
                                    capped1[~res.saturated]))
        self.assertLess(res.honest_fraction, phi)
        self.assertTrue(res.abstain_recommended)

    def test_level2_single_line_weight_saturation(self):
        """Single-line capture (attacker concentrates 0.4*W in ONE line):
        the weight-saturation arm alone must clamp it to kappa*W."""
        L, kappa, phi = 10, 0.25, 0.4
        w = np.concatenate([[40.0], np.full(L - 1, 60.0 / (L - 1))])
        res = line_quorum_cap(w, kappa, phi)
        self.assertTrue(res.triggered)
        self.assertLessEqual(float(res.weights[0]), kappa * float(w.sum()) + 1e-9)

    def test_level2_inactive_below_threshold(self):
        L, kappa, phi = 16, 0.25, 0.4
        w = np.full(L, 1.0 / L)  # no line saturates at kappa=0.25 (1/16 << 1/4)
        veto = np.full(L, 0.02)  # honest veto rates
        capped, _ = per_line_cap(w, kappa)
        res = line_quorum_cap(capped, kappa, phi, line_veto_rates=veto)
        self.assertFalse(res.triggered)
        self.assertFalse(res.abstain_recommended)
        self.assertTrue(np.allclose(res.weights, capped))


class TestDeterminism(unittest.TestCase):
    def test_bit_identical_reruns(self):
        for seed in (1, 2, 3):
            a = tally_ds(*random_vote_set(np.random.default_rng(seed)))
            b = tally_ds(*random_vote_set(np.random.default_rng(seed)))
            self.assertTrue(np.array_equal(a, b))

    def test_fold_order_invariance(self):
        rng = np.random.default_rng(20270140)
        claims, weights = random_vote_set(rng, n_max=32)
        m1 = tally_ds(claims, weights)
        perm = rng.permutation(len(claims))
        m2 = tally_ds(claims[perm], weights[perm])
        self.assertLess(float(np.max(np.abs(m1 - m2))), 1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
