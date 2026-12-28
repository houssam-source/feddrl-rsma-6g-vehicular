"""Shared scenario builder: fleet generation with Byzantine weight injection."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_cfg() -> dict:
    return yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))


def quality_from_snr(snr_db: np.ndarray, cfg: dict) -> np.ndarray:
    th = cfg["sensing"]["snr_quality_map"]["snr_thresholds_db"]
    lv = cfg["sensing"]["snr_quality_map"]["quality_levels"]
    q = np.full(len(snr_db), lv[0])
    for t, l in zip(th, lv):
        q = np.where(snr_db >= t, l, q)
    return q


def make_fleet(cfg: dict, rng: np.random.Generator, byz_weight: float, n: int | None = None):
    """Returns (quality, fingerprint_class, byz_mask) with total Byzantine *weight* ~= byz_weight."""
    n = n or cfg["fleet"]["n_agents"]
    snr = rng.normal(12, 8, n).clip(-5, 35)
    q = quality_from_snr(snr, cfg)
    # fingerprint classes: correlated vantage groups
    fp = rng.integers(0, max(2, n // 8), n)
    # choose Byzantine set greedily to reach target weight
    target = byz_weight * q.sum()
    byz = np.zeros(n, dtype=bool)
    order = rng.permutation(n)
    acc = 0.0
    for i in order:
        if acc >= target:
            break
        byz[i] = True
        acc += q[i]
    return q, fp, byz


def honest_votes(cfg, rng, q, byz_mask, truth):
    """Honest (and correlated-faulty) votes: correct with p_honest_correct (shared fault bit
    per fingerprint class flips the whole class together -> correlated errors stay correlated
    unless the physics veto fires)."""
    n = len(q)
    correct = rng.random(n) < cfg["sensing"]["p_honest_correct"]
    return correct  # True = votes ground truth


def vote_claims(cfg, rng, q, byz_mask, truth):
    correct = honest_votes(cfg, rng, q, byz_mask, truth)
    claims = np.where(correct, truth, "scatterer_moved")  # honest error mode
    claims[byz_mask] = "blocked"  # Byzantine: push false blocked on a LoS link
    return claims
