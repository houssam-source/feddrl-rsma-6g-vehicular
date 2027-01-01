"""Loader + validator for config_unified.yaml (single source of truth)."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config_unified.yaml"

# Keys that MUST exist and be numeric from Phase 1 on; anything else may be
# added by later phases and only needs to be parseable.
REQUIRED = {
    "system": ["N", "K", "d", "c"],
    "fusion": ["quorum_tau", "physics_quorum_phi", "fingerprint_class_cap",
               "p_detect", "p_accuse", "sink_escalate"],
    "attack": ["beta_grid", "beta_paper_grid", "pd_grid_e8"],
    "reputation": ["reputation_init", "reputation_lr", "reputation_floor",
                   "physics_penalty"],
    "experiments": ["seeds", "final_seeds_n", "episodes_per_point"],
    "paths": ["results_dir", "figs_dir", "report"],
}


def load_cfg(path: str | Path | None = None) -> dict:
    p = Path(path) if path else CONFIG_PATH
    with open(p, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    validate_cfg(cfg)
    return cfg


def validate_cfg(cfg: dict) -> None:
    problems = []
    for sec, keys in REQUIRED.items():
        if sec not in cfg:
            problems.append(f"missing section [{sec}]")
            continue
        for k in keys:
            if k not in cfg[sec]:
                problems.append(f"missing {sec}.{k}")
    if problems:
        raise ValueError("config_unified.yaml invalid: " + "; ".join(problems))
    f = cfg["fusion"]
    if not (0.0 < f["quorum_tau"] <= 1.0 and 0.0 < f["physics_quorum_phi"] <= 1.0
            and 0.0 < f["fingerprint_class_cap"] <= 1.0):
        raise ValueError("fusion gates must lie in (0, 1]")
    if f["p_detect"] < 0.5:
        raise ValueError("p_detect < 0.5 breaks the arbiter premise (Thm. 1 regime)")
