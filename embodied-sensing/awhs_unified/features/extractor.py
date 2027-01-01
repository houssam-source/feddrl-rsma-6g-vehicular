"""Block 1: multi-modal vectorization -> FeatureBundle F_t (dropout-safe)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from awhs_unified.features.rf_processor import pl_model_db, rf_features
from awhs_unified.features.telemetry_encoder import telemetry_features


@dataclass
class FeatureBundle:
    f_vis: np.ndarray | None      # (dim,) from visual encoder
    f_rf: np.ndarray              # (12,)
    f_tel: np.ndarray             # (9,)
    vis_probs: np.ndarray | None  # (3,) calibrated visual class probs
    missing: dict                 # modality -> bool
    vec: np.ndarray               # concatenated common-dim vector


RF_DIM, TEL_DIM = 12, 9


def project_to_common(f_vis, f_rf, f_tel, dim: int = 32,
                      proj: dict | None = None, rng=None):
    """Map each modality into the common embedding dim. `proj` holds fitted
    random-projection matrices (fit on TRAIN features only; deterministic from
    the episode seed). One-sided: missing modalities contribute zero + mask."""
    out = np.zeros((3, dim), dtype=np.float64)
    src = [f_vis, f_rf, f_tel]
    sizes = [len(f_vis) if f_vis is not None else 0, RF_DIM, TEL_DIM]
    for m, (vec, s) in enumerate(zip(src, sizes)):
        if vec is None or s == 0:
            continue
        if proj is None:
            g = rng if rng is not None else np.random.default_rng(1234 + m)
            W = g.standard_normal((s, dim)) / np.sqrt(s)
        else:
            W = proj[m]
        out[m] = np.asarray(vec, dtype=float) @ W
    return out


def extract(obs, world=None, rng=None, visual_emb=None, visual_probs=None,
            pl_n: float = 2.4, dim: int = 32, proj=None) -> FeatureBundle:
    """Per-observation feature assembly. visual_emb/probs come from the batched
    encoder call upstream (kept out to avoid a torch dependency here)."""
    f_vis = np.asarray(visual_emb) if visual_emb is not None else None
    vp = np.asarray(visual_probs) if visual_probs is not None else \
        np.full(3, 1 / 3.0)
    if obs.tel is not None and obs.rf is not None and world is not None:
        d = float(np.linalg.norm(obs.tel.pos - world.bs))
        exp_pl = pl_model_db(d, pl_n)
    else:
        d, exp_pl = 100.0, pl_model_db(100.0, pl_n)
    f_rf = rf_features(obs.rf, d, exp_pl)
    f_tel = telemetry_features(obs.tel)
    missing = {"visual": f_vis is None, "rf": obs.rf is None,
               "tel": obs.tel is None}
    common = project_to_common(f_vis, f_rf, f_tel, dim, proj, rng)
    vec = common.reshape(-1)
    return FeatureBundle(f_vis, f_rf, f_tel, vp, missing, vec)
