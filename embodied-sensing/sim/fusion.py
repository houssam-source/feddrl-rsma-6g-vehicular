"""Fusion core: trust-weighted Dempster-Shafer combination with a physics-arbiter veto.

Choice defense (paper Sec. IV-D): Dempster-Shafer with trust discounting over
(1) Bayesian posteriors -- requires a closed hypothesis space and priors the fleet does
    not have under partial observability;
(2) log-opinion pooling -- elegant but needs a trusted auditor for weights and has no
    native veto path.
DS carries an explicit "unknown" mass (open world), admits discounting w_i as a native
operator, and the conjunctive rule with unknown-absorbed conflict stays total (no
Dempster-renormalization division by zero at high conflict -- the regime where a
Byzantine attack lives).
"""
from __future__ import annotations

import numpy as np

HYPOTHESES = ("los", "blocked", "scatterer_moved", "unknown")


def discount(mass: np.ndarray, w: float) -> np.ndarray:
    """Smets discounting: scale all non-unknown mass by w, grow unknown by (1-w)."""
    m = np.asarray(mass, dtype=float).copy()
    m[:-1] *= w
    m[-1] = 1.0 - m[:-1].sum()
    return m


def combine_conjunctive(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Conjunctive rule, open-world: 'unknown' is the full frame Theta = all singletons.

    Set intersections: {i}&cap;{j} = {i} iff i==j else empty (conflict -> unknown);
    Theta &cap; {j} = {j}; Theta &cap; Theta = Theta. Vacuous (pure-unknown) mass is
    therefore the identity, and total conflict lands in 'unknown' instead of triggering
    Dempster's division by zero.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    m = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if i == n - 1 and j == n - 1:
                k = n - 1
            elif i == n - 1:
                k = j
            elif j == n - 1:
                k = i
            elif i == j:
                k = i
            else:
                k = n - 1  # conflict -> unknown
            m[k] += a[i] * b[j]
    return m / max(m.sum(), 1e-12)


def physics_veto(votes: list[dict], truth: str, p_detect: float, p_accuse: float,
                 rng: np.random.Generator) -> np.ndarray:
    """Returns per-vote boolean: True = vetoed by the physics arbiter.

    A vote is vetoed if its claimed hypothesis contradicts the EM-propagation prior.
    The prior forward-simulates the hypothesis signature; violation detection is
    stochastic (p_detect for truly inconsistent votes, p_accuse for false alarms).
    """
    vetoed = np.zeros(len(votes), dtype=bool)
    for i, v in enumerate(votes):
        consistent = (v["claim"] == truth)
        if not consistent:
            vetoed[i] = rng.random() < p_detect
        else:
            vetoed[i] = rng.random() < p_accuse
    return vetoed


def tally(votes: list[dict], vetoed: np.ndarray | None = None) -> np.ndarray:
    """Aggregate discounted votes into one belief mass vector (descending-weight order
    for numerical determinism)."""
    fused = np.zeros(len(HYPOTHESES))
    fused[-1] = 1.0  # vacuous prior
    order = np.argsort([-v["w"] for v in votes])
    for idx in order:
        v = votes[idx]
        w = 0.0 if (vetoed is not None and vetoed[idx]) else v["w"]
        m = np.zeros(len(HYPOTHESES))
        m[HYPOTHESES.index(v["claim"])] = 1.0
        fused = combine_conjunctive(fused, discount(m, w))
    return fused


def decide(fused: np.ndarray, tau: float, phi: float,
           physics_consistent_weight: float) -> tuple[str, bool]:
    """Accept iff top mass >= tau AND physics-consistent weight >= phi (quorum-gated)."""
    top = int(np.argmax(fused[:-1]))
    accepted = fused[top] >= tau and physics_consistent_weight >= phi
    return HYPOTHESES[top], bool(accepted)
