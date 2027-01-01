"""Multi-modal observation contracts shared by real loaders and the Digital Twin.

Every stage downstream consumes MultiModalObservation regardless of provenance;
data_provenance is carried per observation and must be one of the four allowed
tags (schemas.ArtifactMeta).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PROVENANCE = ("real_dataset", "physics_simulated_digital_twin",
              "adversarial_injected", "committed_repo_artifact")


@dataclass
class VisualFeed:
    frame: np.ndarray          # (C, H, W) float32 in [0, 1]
    t_gen: float               # hardware clock at exposure


@dataclass
class RFTrace:
    rsrp_dbm: np.ndarray       # (K,) subcarrier received power
    snr_db: np.ndarray         # (K,) subcarrier SNR
    t_gen: float
    h_est: np.ndarray | None = None   # (K,) complex channel, if carried


@dataclass
class Telemetry:
    pos: np.ndarray            # (3,) x,y,z meters
    vel: np.ndarray            # (3,) m/s
    battery: float             # fraction remaining
    link_q: float              # 0..1 nominal link quality
    t_gen: float               # hardware clock
    gps_ok: bool = True


@dataclass
class MultiModalObservation:
    node: int
    slot: int                  # decision-slot index
    visual: VisualFeed | None
    rf: RFTrace | None
    tel: Telemetry | None
    t_rx: float                # arrival time at fusion point
    provenance: str = "physics_simulated_digital_twin"
    truth: str | None = None   # ground-truth link state (twin/eval only)
    compromised: bool = False  # set by attacks.py, for audit metrics ONLY
    strategy: str = "honest"   # audit tag: which attack touched this obs
    missing: dict = field(default_factory=dict)   # modality -> bool dropout

    @property
    def aoi(self) -> float:
        """True Age of Information at the fusion point: t_rx - min(t_gen)."""
        gens = [o.t_gen for o in (self.visual, self.rf, self.tel)
                if o is not None]
        return self.t_rx - min(gens) if gens else float("inf")
