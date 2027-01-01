"""Time alignment + explicit AoI (Block 2 pre-stage).

Asynchronous modality clocks are aligned onto the decision-slot clock; a
timestamp whose implied AoI is negative (t_gen in the future) is a forged-clock
tell (stale_replay) and is flagged, not silently clipped away.
"""
from __future__ import annotations

import numpy as np


def aoi_table(obs_by_node: dict, now: float) -> dict:
    """node -> AoI seconds at the fusion point."""
    out = {}
    for i, o in obs_by_node.items():
        out[int(i)] = max(now - min(
            [c.t_gen for c in (o.visual, o.rf, o.tel) if c is not None],
            default=now), 0.0)
    return out


def align_to_slots(events: list[tuple[float, dict]], slot_len: float):
    """events [(t, payload)] -> {slot: payload} taking the LATEST event per slot."""
    slots: dict[int, dict] = {}
    for t, p in sorted(events, key=lambda e: e[0]):
        slots[int(t // slot_len)] = p
    return slots


def clock_skew(obs_by_node: dict, now: float):
    """(median skew, forged_flags) — future-dated t_gen vs wall time."""
    skews, forged = [], []
    for i, o in obs_by_node.items():
        gens = [c.t_gen for c in (o.visual, o.rf, o.tel) if c is not None]
        if not gens:
            continue
        latest = max(gens)
        skews.append(now - latest)
        if latest > now + 1e-9:
            forged.append(int(i))
    return (float(np.median(skews)) if skews else 0.0), forged
