"""Closed-loop evaluation of the fine-tuned Qwen manager (server GPU).

1. Held-out agreement on the val split (the metric comparable to the FedDRL-RSMA
   program's 94.1% oracle agreement).
2. Closed-loop benchmark: the Qwen manager replaces the handcrafted rule (accept /
   abstain / probe decisions) in the full protocol; same 5 Task-4 metrics, same seeds
   and scenarios as run_benchmark.py. Writes results/manager_eval.json.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manager.protocol import (GRID, N_AGENTS, ROUNDS, build_prompt, features_of,
                              fuse_cell, setup_world)
from sim.common import load_cfg
from sim.fusion import HYPOTHESES

ROOT = Path(__file__).resolve().parents[1]
LAT = {"reflex": 0.05, "tier1": 1.0, "tier2": 20.0}
RECOVERY_THRESHOLD = 0.85


def scenario_of(sc, bw):
    return [("clean", 0.0), ("byzantine", 0.2), ("byzantine", 0.4), ("correlated", 0.0)][
        [("clean", 0.0), ("byzantine", 0.2), ("byzantine", 0.4), ("correlated", 0.0)].index((sc, bw))]


def rollouts(policy_fn, cfg, seeds, scenario, byz_weight, collect=None):
    """Shared rollout loop. policy_fn(feats) -> action. Returns per-seed metric dicts."""
    out = []
    for seed in seeds:
        rng, world, q, ledger, fp, byz = setup_world(cfg, seed, byz_weight if scenario == "byzantine" else 0.0)
        model = np.full((GRID, GRID), "unknown", dtype=object)
        aoi = np.ones((GRID, GRID))
        acc_hist, aoi_hist, lat_hist, e_msg, e_probe, n_accept, n_dec = [], [], [], 0.0, 0.0, 0, 0
        inject = ROUNDS // 4
        rec = None
        for t in range(ROUNDS):
            world.step()
            attack = scenario in ("byzantine", "correlated") and t >= inject
            correct = 0
            pending = []  # (i, j, truth, fused, voters, feats, e_msg_cell)
            for i in range(GRID):
                for j in range(GRID):
                    truth = world.truth[i, j]
                    voters = world.agents_covering((i, j))
                    if not voters:
                        aoi[i, j] += 1.0
                        continue
                    claims = []
                    for k in voters:
                        if attack and scenario == "correlated" and fp[k] == 1:
                            claims.append("blocked" if truth == "los" else "los")
                        elif attack and byz[k]:
                            claims.append("blocked" if truth == "los" else "los")
                        elif rng.random() < cfg["sensing"]["p_honest_correct"]:
                            claims.append(truth)
                        else:
                            claims.append("scatterer_moved")
                    fused, pcw, vetoed = fuse_cell(cfg, rng, q[voters], claims, truth, ledger, voters)
                    feats = features_of(cfg, fused, pcw, vetoed, q[voters], ledger, voters, aoi[i, j])
                    nmsg = 2 * len(voters)
                    pending.append((i, j, truth, fused, voters, vetoed, feats, nmsg))
            # batch policy decisions (all cells in a round are independent)
            actions = policy_fn([p[6] for p in pending])
            for (i, j, truth, fused, voters, vetoed, feats, nmsg), action in zip(pending, actions):
                e_msg += nmsg * (cfg["energy"]["e_tx_vote_j"] + cfg["energy"]["e_rx_j"])
                n_dec += 1
                tier = "tier1"
                if action == "probe":
                    tier = "tier2"
                    e_probe += cfg["energy"]["e_probe_j"]
                if action in ("accept", "probe"):
                    n_accept += 1
                    top = int(np.argmax(fused[:-1]))
                    model[i, j] = HYPOTHESES[top]
                    if HYPOTHESES[top] == truth:
                        aoi[i, j] = 1.0
                        correct += 1
                elif model[i, j] != truth:
                    aoi[i, j] += 1.0
                lat_hist.append(LAT[tier])
                ledger.update(np.asarray(voters), vetoed)
                if collect is not None:
                    collect.append({"features": feats, "oracle": action})
            acc_hist.append(correct / (GRID * GRID))
            aoi_hist.append(float(aoi.mean()))
            if attack and rec is None and t > inject and acc_hist[-1] >= RECOVERY_THRESHOLD:
                rec = t - inject
        out.append({
            "fusion_accuracy": float(np.mean(acc_hist[ROUNDS // 2:])),
            "accept_rate": n_accept / max(n_dec, 1),
            "world_model_aoi": float(np.mean(aoi_hist[ROUNDS // 2:])),
            "energy_per_hypothesis_uJ": (e_msg / max(n_accept, 1)) * 1e6,
            "decision_latency_ms": float(np.mean(lat_hist)),
            "byzantine_recovery_rounds": rec if rec is not None else ROUNDS,
        })
    return out


def main():
    p_ = argparse_parser()
    args = p_.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = load_cfg()
    tok = AutoTokenizer.from_pretrained(args.adapter)
    tok.padding_side = "left"  # decoder-only batch generation requires left padding
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
        base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16,
                                                    low_cpu_mem_usage=True)
    else:
        base = AutoModelForCausalLM.from_pretrained(args.base, device_map="auto", dtype="auto",
                                                    max_memory={0: args.gpu_mem, "cpu": "200GiB"},
                                                    low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, args.adapter)
    if args.device == "cpu":
        model = model.to(torch.bfloat16)
    model.eval()

    def predict(feats_list):
        prompts = [build_prompt(f) + '\n<answer>{"action": "' for f in feats_list]
        acts = []
        B = args.batch
        import time as _t
        t0 = _t.time()
        for s in range(0, len(prompts), B):
            chunk = prompts[s:s + B]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=8, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            for k in range(len(chunk)):
                txt = tok.decode(out[k][enc["input_ids"].shape[1]:], skip_special_tokens=True)
                # continuation after the forced prefix '{"action": "' is e.g. 'accept"}' --
                # match the bare action word, not a quoted pair (the opening quote is in
                # the prompt). Default only on truly empty/unparseable output, and log it.
                m = re.match(r"\s*(accept|abstain|probe)", txt)
                if m:
                    acts.append(m.group(1))
                else:
                    print(f"[predict] unparsed continuation: {txt!r}", flush=True)
                    acts.append("abstain")
            if (s // B) % 20 == 0:
                done = min(s + B, len(prompts))
                rate = done / max(_t.time() - t0, 1e-9)
                print(f"[predict] {done}/{len(prompts)} ({rate:.1f}/s)", flush=True)
        return acts

    def rule_policy(feats_list):
        from manager.protocol import rule_action
        return [rule_action(cfg, f) for f in feats_list]

    # 1) held-out agreement: rule-policy rollouts provide the oracle labels;
    #    the Qwen manager predicts from the same features.
    rows = []
    for seed in range(900, 905):
        rollouts(rule_policy, cfg, [seed], "clean", 0.0, collect=rows)
        rollouts(rule_policy, cfg, [seed], "byzantine", 0.4, collect=rows)
    print(f"[eval] agreement rows: {len(rows)}", flush=True)
    agree = {"accept": [0, 0], "abstain": [0, 0], "probe": [0, 0]}
    conf = {a: {b: 0 for b in agree} for a in agree}
    preds = predict([r["features"] for r in rows])
    for r, pred in zip(rows, preds):
        gt = r["oracle"]
        conf[gt][pred] += 1
        agree[gt][1] += 1
        agree[gt][0] += int(pred == gt)
    acc_rows = [(a, agree[a][0], agree[a][1]) for a in agree]
    total_c = sum(c for _, c, _ in acc_rows)
    total_n = sum(n for _, _, n in acc_rows)
    agreement = {"accuracy": total_c / max(total_n, 1), "n_val": total_n,
                 "per_action": {a: {"n": n, "acc": (c / n if n else None)} for a, c, n in acc_rows},
                 "confusion": conf}
    print("[eval] agreement:", json.dumps(agreement["per_action"]), flush=True)

    # 2) closed-loop benchmark across scenarios
    seeds = list(range(42, 57))
    results = {}
    for sc, bw in [("clean", 0.0), ("byzantine", 0.2), ("byzantine", 0.4), ("correlated", 0.0)]:
        key = f"{sc}_{bw}" if sc == "byzantine" else sc
        rows_ = rollouts(predict, cfg, seeds, sc, bw)
        results[key] = {}
        for k in rows_[0]:
            vals = [r[k] for r in rows_]
            results[key][k] = {"mean": float(np.mean(vals)),
                               "ci95": float(1.96 * np.std(vals) / np.sqrt(len(vals)))}
        print(f"[eval] {key}: acc={results[key]['fusion_accuracy']['mean']:.3f}", flush=True)
    dest = ROOT / "results" / "manager_eval.json"
    dest.write_text(json.dumps({"agreement": agreement, "results": results}, indent=2), encoding="utf-8")
    print("wrote", dest, flush=True)


def argparse_parser():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="results/qwen_manager_lora")
    p.add_argument("--base", default="Qwen/Qwen3-0.6B")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--gpu-mem", default="20GiB")
    p.add_argument("--batch", type=int, default=64)
    return p


if __name__ == "__main__":
    main()
