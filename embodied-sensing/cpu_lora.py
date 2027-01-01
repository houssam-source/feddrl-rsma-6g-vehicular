"""Fallback: fp32 LoRA on CPU (bitsandbytes 4-bit needs GPU headroom the
shared node does not have — logged). Same adapter config (r=16, alpha=32),
1 epoch, capped rows, torch threads=48. Honest deviation: QLoRA-spec training
awaits GPU; this run reports what CPU can do inside the budget."""
import json
import time
from pathlib import Path

import torch

torch.set_num_threads(48)

from peft import LoraConfig, TaskType, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

rows = [json.loads(l) for l in Path(
    "results/unified/manager_dataset_unified.jsonl").read_text(
    encoding="utf-8").splitlines() if l.strip()]
tr = [r for r in rows if r["split"] == "train"][:1500]
va = [r for r in rows if r["split"] == "val"][:300]
print(f"cpu-lora: {len(tr)} train / {len(va)} val", flush=True)

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B",
                                             torch_dtype=torch.float32,
                                             low_cpu_mem_usage=True)
model.config.use_cache = False
model.enable_input_require_grads()
lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"],
                  task_type=TaskType.CAUSAL_LM)
model = get_peft_model(model, lcfg)
model.print_trainable_parameters()


def enc(r):
    p = tok(r["prompt"]).input_ids
    c = tok(json.dumps({"action": r["oracle"]}) + tok.eos_token,
            add_special_tokens=False).input_ids
    return p + c, [-100] * len(p) + c


def batch(rs):
    es = [enc(r) for r in rs]
    L = min(max(len(e[0]) for e in es), 448)
    x = torch.full((len(es), L), tok.pad_token_id, dtype=torch.long)
    at = torch.zeros(len(es), L, dtype=torch.long)
    lb = torch.full((len(es), L), -100, dtype=torch.long)
    for i, (ids, labs) in enumerate(es):
        n = min(len(ids), L)
        x[i, :n] = torch.tensor(ids[:n])
        at[i, :n] = 1
        lb[i, :n] = torch.tensor(labs[:n])
    return x, at, lb


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                        lr=2e-4)
bs = 8
t0 = time.perf_counter()
curve = []
for ep in range(1):
    tot = 0.0
    for k in range(0, len(tr), bs):
        x, at, lb = batch(tr[k:k + bs])
        out = model(input_ids=x, attention_mask=at, labels=lb)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        tot += float(out.loss) * len(x)
        if (k // bs) % 25 == 0:
            print(f"  step {k // bs} loss {float(out.loss):.3f} "
                  f"({time.perf_counter()-t0:.0f}s)", flush=True)
    curve.append(tot / max(len(tr), 1))
    print("epoch loss", curve[-1], flush=True)
    with torch.no_grad():
        vl = 0.0
        for k in range(0, len(va), bs):
            x, at, lb = batch(va[k:k + bs])
            vl += float(model(input_ids=x, attention_mask=at,
                              labels=lb).loss) * len(x)
        print("val nll", vl / len(va), flush=True)
Path("results/unified/qwen_qlora_ckpt").mkdir(exist_ok=True)
model.save_pretrained("results/unified/qwen_qlora_ckpt")
tok.save_pretrained("results/unified/qwen_qlora_ckpt")
json.dump({"variant": "cpu-fp32-lora (QLoRA-spec blocked by shared GPU)",
           "curve": curve, "wall_s": time.perf_counter() - t0,
           "rows": len(tr)},
          open("results/unified/qlora_cpu_fit.json", "w"), indent=2)
print("SAVED cpu-lora adapter", flush=True)
