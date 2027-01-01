"""Typed contracts between pipeline stages (single source of truth: config_unified.yaml).

Phase 1 defines the arbitration-stage schemas; later phases append input/feature/
temporal/confidence/manager/compression/coordination schemas here without changing
existing ones.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np


@dataclass
class Vote:
    node: int
    claim: str            # one of ("los", "blocked", "scatterer_moved", "unknown")
    w: float              # pre-fusion trust weight (quality * reputation * freshness)
    line: int = -1        # axis-line id; -1 = singleton (its own line)
    age_slots: float = 0.0


@dataclass
class LineStats:
    """Per-line aggregate after intra-line fold and Level-1 cap."""
    lid: int
    claims: np.ndarray
    w: np.ndarray                 # surviving (post-veto, post-cap) member weights
    mass: np.ndarray              # 5-slot DS mass (los, blocked, scatterer, unknown, sink)
    surv_w: float
    total_w: float
    saturated: bool = False       # sat at Level-1 kappa ceiling
    level2_scale: float = 1.0


@dataclass
class BeliefOutcome:
    """Arbitration output B_t (Block 4)."""
    mass: np.ndarray              # 5-slot fused mass
    top: str
    accepted: bool
    pcw: float                    # physics-consistent weight fraction
    sink_mass: float              # absorbing-conflict mass -> escalation signal
    escalated: bool = False       # sink crossed escalation threshold
    abstain_recommended: bool = False  # line-quorum cap could not restore quorum
    lines: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "mass": np.asarray(self.mass).tolist(),
            "top": self.top,
            "accepted": self.accepted,
            "pcw": float(self.pcw),
            "sink_mass": float(self.sink_mass),
            "escalated": bool(self.escalated),
            "abstain_recommended": bool(self.abstain_recommended),
            "n_lines": len(self.lines),
        }


@dataclass
class ArtifactMeta:
    """Every JSON/CSV artifact under results/unified/ embeds this block."""
    run_id: str
    timestamp_utc: str
    code_sha256: dict[str, str]
    seed: int | None
    n_trials: int | None
    hardware: str
    cuda_available: bool
    versions: dict[str, str]
    data_provenance: str          # real_dataset | physics_simulated_digital_twin
    #                          | adversarial_injected | committed_repo_artifact
    wall_time_s: float
    assumptions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(paths: list[str]) -> dict[str, str]:
    return {p: sha256_file(p) for p in paths}


def meta_dict(**kw: Any) -> dict:
    """Build a meta block from keyword args, failing loudly on missing fields."""
    required = ["run_id", "timestamp_utc", "seed", "data_provenance"]
    missing = [k for k in required if k not in kw]
    if missing:
        raise ValueError(f"meta block missing required fields: {missing}")
    return kw
