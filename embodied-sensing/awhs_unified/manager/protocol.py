"""Structured manager interface + fast-path router (Block 5 entry).

Tier discipline:
  Tier-0 reflex  (<1 ms): fresh clean-majority beliefs never reach the manager.
  Tier-1 handcrafted (rule_action, unified-style features) handles clear margins.
  Tier-2 deliberative: ONLY contested/thin-margin/high-sink/high-anomaly events
  go to the QLoRA manager, with a hard timeout and deterministic fallback.

Action schema (JSON-validated, matching manager/protocol.py label space):
  {"action": "accept"|"escalate"|"probe"|"abstain",
   "plan_mission": [zone_ids], "select_agents": [node_ids],
   "request_more_observations": [line_ids]}
"""
from __future__ import annotations

import json

ACTIONS = ("accept", "escalate", "probe", "abstain")
VALID = set(ACTIONS)


def make_features(mass, pcw, top, accepted, escalated, sink_mass, mean_aoi,
                  n_lines, abstain=False) -> dict:
    m = [float(x) for x in mass[:3]]
    srt = sorted(m, reverse=True)
    return {"top_mass": round(srt[0], 4),
            "runner_up": round(srt[1], 4),
            "margin": round(srt[0] - srt[1], 4),
            "physics_consistent_w": round(float(pcw), 4),
            "sink_mass": round(float(sink_mass), 4),
            "mean_aoi": round(float(mean_aoi), 3),
            "n_lines": int(n_lines),
            "abstain_recommended": bool(abstain)}


def rule_action(feats: dict, tau=0.6, phi=0.4, margin_local=0.2,
                stale_slots=3.0) -> str:
    """Unified handcrafted oracle (Tier-1 / fallback): mirrors manager.protocol
    plus sink-escalation signal from the dead-sink fix."""
    ok = feats["top_mass"] >= tau and feats["physics_consistent_w"] >= phi
    if ok:
        return "accept" if feats["margin"] >= margin_local else "escalate"
    if feats.get("abstain_recommended") or feats["sink_mass"] > 0.15:
        return "probe"
    return "probe" if feats["mean_aoi"] >= stale_slots else "abstain"


def needs_deliberation(feats: dict, sink_hi=0.15, thin=0.12) -> bool:
    """Router gate: only contested events reach Tier-2."""
    ok = feats["top_mass"] >= 0.6 and feats["physics_consistent_w"] >= 0.4
    return (not ok) or feats["margin"] < thin or feats["sink_mass"] > sink_hi


def build_prompt(feats: dict) -> str:
    return (
        "You are the fleet coordination manager of an embodied 6G IoT sensing "
        "system. Given the fused dead-sink Dempster-Shafer belief for a link-state "
        "decision, choose ONE action: 'accept' (quorums met, comfortable margin), "
        "'escalate' (quorums met, thin margin), 'probe' (quorums failed or high "
        "absorbed conflict — schedule active sensing), or 'abstain' (quorums "
        "failed, data fresh, keep previous model value).\n"
        f"State: top mass={feats['top_mass']}, runner-up={feats['runner_up']}, "
        f"margin={feats['margin']}, physics-consistent weight="
        f"{feats['physics_consistent_w']}, absorbed conflict={feats['sink_mass']}, "
        f"mean AoI={feats['mean_aoi']}, lines={feats['n_lines']}, "
        f"abstain recommended={feats['abstain_recommended']}.\n"
        'Respond with JSON only: {"action": "..."}')


def validate_json(text: str) -> dict | None:
    """Strict schema validation; returns None on any violation."""
    try:
        obj = json.loads(text)
    except Exception:
        return None
    if not isinstance(obj, dict) or "action" not in obj:
        return None
    if obj["action"] not in VALID:
        return None
    for k in ("plan_mission", "select_agents", "request_more_observations"):
        if k in obj and not isinstance(obj[k], list):
            return None
        obj.setdefault(k, [])
    return obj
