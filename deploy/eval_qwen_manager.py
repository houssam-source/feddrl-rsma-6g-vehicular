"""Evaluate a fine-tuned Qwen manager adapter on held-out labeled rows (server GPU).

Reports JSON-label accuracy and a greedy/beam/full confusion matrix, then exports the
predictions for integration into agents.manager as a learned select() backend.
"""

import argparse
import json
import re
from pathlib import Path


def build_prompt(row: dict) -> str:
    f = row["features"]
    u = row["utilities"]
    return (
        "You are the controller-selection manager of a 6G vehicular BS. Given the network "
        "state, choose ONE controller for the next mini-slot: 'greedy' (fast, ~2 ms), 'beam' "
        "(A* search, ~12 ms), or 'full' (A* search, ~40 ms).\n"
        f"State: mean normalized uRLLC AoI={f['aoi']:.3f}, AoI slope={f['aoi_slope']:+.4f}, "
        f"belief prediction error={f['belief_err']:.4f}.\n"
        f"Recent per-tier utility: greedy={u['greedy']:.3f}, beam={u['beam']:.3f}, "
        f"full={u['full']:.3f}.\n"
        "Respond with JSON only: {\"controller\": \"...\"}"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="results/benchmarks/qwen_manager_lora")
    p.add_argument("--data", default="results/benchmarks/manager_dataset.jsonl")
    p.add_argument("--base", default="Qwen/Qwen3-0.6B")
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    n_val = max(len(rows) // 5, 8)
    val = rows[-n_val:]

    tok = AutoTokenizer.from_pretrained(args.adapter)
    base = AutoModelForCausalLM.from_pretrained(
        args.base, device_map="auto", dtype="auto",
        max_memory={0: "5GiB", "cpu": "200GiB"}, low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    tiers = ("greedy", "beam", "full")
    conf = {t: {u: 0 for u in tiers} for t in tiers}
    correct = 0
    per_tier = {t: [0, 0] for t in tiers}
    for r in val:
        prompt = build_prompt(r) + '\n<answer>{"controller": "'
        ids = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=12, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r'(greedy|beam|full)', text)
        pred = m.group(1) if m else "greedy"
        gold = r["oracle"]
        conf[gold][pred] += 1
        correct += int(pred == gold)
        per_tier[gold][0] += int(pred == gold)
        per_tier[gold][1] += 1

    n = len(val)
    print(f"[eval] adapter={args.adapter}")
    print(f"[eval] label accuracy: {correct}/{n} = {correct/n:.3f}")
    for t in tiers:
        tot = per_tier[t][1]
        acc = per_tier[t][0] / tot if tot else 0.0
        print(f"[eval]   oracle={t:6s} n={tot:3d} acc={acc:.3f} preds={conf[t]}")
    (Path(args.adapter) / "eval_metrics.json").write_text(json.dumps({
        "accuracy": correct / n, "n_val": n,
        "per_tier": {t: {"n": per_tier[t][1], "acc": (per_tier[t][0] / per_tier[t][1]) if per_tier[t][1] else 0.0} for t in tiers},
        "confusion": conf,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
