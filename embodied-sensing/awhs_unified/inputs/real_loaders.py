"""Real-modality ingestion loaders (video/image dirs, RF CSV, telemetry CSV/
JSONL). Built and unit-tested against synthetic fixtures; NO real field dataset
exists on the server (Phase 0 audit), so nothing downstream is labeled
'real_dataset' unless files are actually supplied.

Constraints logged: torchvision/cv2 absent on the offline node -> image frames
read via PIL (PNG/JPG); video container decoding is NOT available offline, the
loader therefore accepts extracted frame sequences (documented limitation).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from awhs_unified.inputs.base import (MultiModalObservation, RFTrace,
                                      Telemetry, VisualFeed)

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif"}


def load_image_frames(path: str | Path, size: int = 32) -> np.ndarray:
    """Load an ordered frame sequence (sorted file names) -> (T, 1, H, W) float32."""
    from PIL import Image
    p = Path(path)
    files = sorted([f for f in (p.iterdir() if p.is_dir() else [p])
                    if f.suffix.lower() in IMG_EXT])
    if not files:
        raise FileNotFoundError(f"no image frames under {path}")
    out = np.zeros((len(files), 1, size, size), dtype=np.float32)
    for t, f in enumerate(files):
        im = Image.open(f).convert("L").resize((size, size))
        out[t, 0] = np.asarray(im, dtype=np.float32) / 255.0
    return out


def load_rf_csv(path: str | Path) -> np.ndarray:
    """RF trace CSV: header with rsrp_dbm_0..rsrp_dbm_K-1 (and/or snr_db_*).
    Returns (T, K) array of the first block found."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        raise ValueError(f"empty RF csv {path}")
    header = [h.strip().lower() for h in rows[0]]
    cols = [j for j, h in enumerate(header) if h.startswith(("rsrp_dbm", "snr_db"))]
    if not cols:
        raise ValueError(f"no rsrp_dbm_*/snr_db_* columns in {path}")
    data = np.array([[float(r[j]) for j in cols] for r in rows[1:]], dtype=float)
    return data


def load_telemetry(path: str | Path):
    """Telemetry CSV (x,y,z,vx,vy,vz,battery,link_q,t) or JSONL with the same
    keys. Yields dicts row-by-row (streaming, log-safe)."""
    p = Path(path)
    if p.suffix.lower() in (".jsonl", ".ndjson"):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
    else:
        with open(p, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                yield {k: (float(v) if v not in ("", None) else np.nan)
                       for k, v in row.items()}


def build_observations(video_dir, rf_csv, telemetry_csv, slot_clock=1.0):
    """Assemble MultiModalObservation records from the three real sources;
    t_gen from telemetry clock, t_rx assumed capture wall-time."""
    frames = load_image_frames(video_dir) if video_dir else None
    rf = load_rf_csv(rf_csv) if rf_csv else None
    tels = list(load_telemetry(telemetry_csv)) if telemetry_csv else []
    t_max = max(len(frames) if frames is not None else 0,
                len(rf) if rf is not None else 0, len(tels))
    obs = {}
    for t in range(t_max):
        vis = VisualFeed(frames[t], t_gen=t * slot_clock) \
            if frames is not None and t < len(frames) else None
        rft = RFTrace(rf[t], rf[t] * 0 + 10.0, t_gen=t * slot_clock) \
            if rf is not None and t < len(rf) else None
        tel = Telemetry(
            pos=np.array([tels[t]["x"], tels[t]["y"], tels[t]["z"]]),
            vel=np.array([tels[t].get("vx", 0.0), tels[t].get("vy", 0.0),
                          tels[t].get("vz", 0.0)]),
            battery=float(tels[t].get("battery", 1.0)),
            link_q=float(tels[t].get("link_q", 0.5)),
            t_gen=float(tels[t].get("t", t * slot_clock))) \
            if t < len(tels) else None
        missing = {"visual": vis is None, "rf": rft is None, "tel": tel is None}
        obs[t] = MultiModalObservation(
            node=-1, slot=t, visual=vis, rf=rft, tel=tel,
            t_rx=t * slot_clock, provenance="real_dataset",
            missing=missing)
    return obs
