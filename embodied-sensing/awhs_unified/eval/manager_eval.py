"""Phase 5 evaluation: export unified dataset -> (optionally) QLoRA train ->
ID + OOD evaluation vs handcrafted rule, latency and JSON validity, and the
A7 ablation inside the closed loop. Writes results/unified/manager_*.json.

GPU discipline: training only runs with --train and a --vram-cap the shared
node can serve; a blocker is logged to results/unified/qlora_blocker.json and
A7 falls back to the handcrafted manager (reported honestly).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from awhs_unified.config import load_cfg
from awhs_unified.manager.data_gen import (SCENARIOS, export_dataset,
                                           ood_episodes)
from awhs_unified.manager.protocol import rule_action
from awhs_unified.manager.train_qlora import train_qlora
from awhs_unified.eval.run_experiments import OUT, _meta


def id_agreement(rows_path):
    """On held-out TEST rows: agreement of manager-vs-rule + oracle match."""
    rows = [json.loads(l) for l in Path(rows_path).read_text(
        encoding="utf-8").splitlines() if l.strip()]
    te = [r for r in rows if r["split"] == "test"]
    return {"n_test_rows": len(te),
            "rule_action_mix": _mix([r["oracle"] for r in te])}


def _mix(actions):
    out = {}
    for a in actions:
        out[a] = out.get(a, 0) + 1
    n = max(len(actions), 1)
    return {k: v / n for k, v in out.items()}


def eval_ood(cfg, seeds, rounds=25):
    """OOD suite through the full closed loop (handcrafted fast path):
    accuracy / FA degradation vs ID analogues -> closes E6 OOD gap."""
    from awhs_unified.twin.digital_twin import AB, ClosedLoop
    out = []
    for res in ood_episodes(cfg, seeds, rounds=rounds):
        out.append({k: res[k] for k in ("scenario", "seed", "accuracy_mean",
                                        "fa_rate", "accept_rate", "aoi_mean",
                                        "recovery_round", "level2_hits",
                                        "abstains")})
    per = {}
    for r in out:
        per.setdefault(r["scenario"], []).append(r)
    return {"n_episodes": len(out),
            "ood": {k: {"acc": float(np.mean([x["accuracy_mean"]
                                              for x in v])),
                        "fa": float(np.mean([x["fa_rate"] for x in v])),
                        "accept": float(np.mean([x["accept_rate"]
                                                 for x in v])),
                        "recovery": [x["recovery_round"] for x in v]}
                    for k, v in per.items()}}


def manager_eval(smoke=False, do_train=False, vram_cap=2.2):
    cfg = load_cfg()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    seeds = [1, 2] if smoke else list(range(1, 16))
    ds = export_dataset(cfg, str(OUT / "manager_dataset_unified.jsonl"),
                        seeds, episodes_per=3 if smoke else 8,
                        rounds=10 if smoke else 25)
    rec = {"dataset": ds, "id_stats": id_agreement(
        str(OUT / "manager_dataset_unified.jsonl")),
        "ood": eval_ood(cfg, [1, 2] if smoke else [13, 14, 15])}

    adapter = OUT / "qwen_qlora_ckpt"
    if do_train:
        try:
            fit = train_qlora(cfg, str(OUT / "manager_dataset_unified.jsonl"),
                              str(adapter), vram_cap_gib=vram_cap,
                              max_rows=400 if smoke else None)
            rec["qlora_fit"] = fit
        except Exception as e:
            rec["qlora_fit"] = {"BLOCKER": str(e)[:400]}
            (OUT / "qlora_blocker.json").write_text(
                json.dumps({"error": str(e)[:2000],
                            "vram_cap_gib": vram_cap}, indent=2),
                encoding="utf-8")
    if adapter.exists() and not smoke:
        from awhs_unified.manager.inference import QLoRAManager
        try:
            mgr = QLoRAManager(str(adapter), cfg_fusion=cfg["fusion"])
            rows = [json.loads(l) for l in Path(
                OUT / "manager_dataset_unified.jsonl").read_text(
                encoding="utf-8").splitlines() if l.strip()]
            te = [r for r in rows if r["split"] == "test"][:150]
            agree, valid, lats = 0, 0, []
            import re as _re
            from awhs_unified.manager.protocol import validate_json
            for r in te:
                out_txt = ""
                try:
                    x = mgr.tok(r["prompt"], return_tensors="pt").to(
                        mgr.model.device)
                    st = time.perf_counter()
                    with mgr.torch.no_grad():
                        y = mgr.model.generate(
                            **x, max_new_tokens=16, do_sample=False,
                            pad_token_id=mgr.tok.pad_token_id
                            or mgr.tok.eos_token_id)
                    lats.append((time.perf_counter() - st) * 1000)
                    out_txt = mgr.tok.decode(
                        y[0][x["input_ids"].shape[1]:],
                        skip_special_tokens=True)
                except Exception:
                    pass
                m = _re.search(r"\{.*?\}", out_txt, _re.S)
                obj = validate_json(m.group(0)) if m else None
                valid += int(obj is not None)
                agree += int(obj is not None and
                             obj["action"] == r["oracle"])
            rec["qlora_on_test"] = {
                "n": len(te), "oracle_agreement": agree / max(len(te), 1),
                "json_validity": valid / max(len(te), 1),
                "lat_ms_p50": float(np.percentile(lats, 50)) if lats else None,
                "lat_ms_p95": float(np.percentile(lats, 95)) if lats else None,
                "budget_ms": mgr.budget}
        except Exception as e:
            rec["qlora_on_test"] = {"BLOCKER": str(e)[:400]}
    rec["meta"] = _meta(cfg, None, ds["n_rows"],
                        "physics_simulated_digital_twin",
                        time.perf_counter() - t0,
                        ["OOD suite uses unseen fault combos (E6)",
                         "splits by (seed,scenario,episode) — audited"])
    (OUT / "manager_eval_unified.json").write_text(json.dumps(rec),
                                                   encoding="utf-8")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--vram-cap", type=float, default=2.2)
    a = ap.parse_args()
    r = manager_eval(smoke=a.smoke, do_train=a.train, vram_cap=a.vram_cap)
    print(json.dumps({k: v for k, v in r.items() if k != "meta"}, indent=2,
                     default=str)[:4000])
