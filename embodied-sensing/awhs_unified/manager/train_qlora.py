"""Block 5: Qwen3-0.6B QLoRA fine-tuning — budget-aware manual SFT loop
(trl/datasets are NOT installed on the offline node; plain
transformers+peft+bitsandbytes equivalent of manager/finetune_qwen.py).

4-bit NF4 base + bf16 LoRA (r/alpha/dropout/lr from config_unified.yaml),
grad checkpointing, cosine schedule, early stop on val NLL, adapter saved to
results/unified/qwen_qlora_ckpt/. VRAM is capped (shared GPU): if the GPU
cannot serve the cap, training RAISES with a logged blocker — never faked.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path


def train_qlora(cfg: dict, data_path: str, out_dir: str,
                model_name: str = "Qwen/Qwen3-0.6B", vram_cap_gib: float = 2.2,
                max_rows: int | None = None, log=print):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)

    q = cfg["manager"]["qlora"]
    rows = [json.loads(l) for l in Path(data_path).read_text(
        encoding="utf-8").splitlines() if l.strip()]
    if max_rows:
        rows = rows[:max_rows]
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    log(f"[qlora] {len(tr)} train / {len(va)} val rows")

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=bnb, device_map="auto",
            max_memory={0: f"{vram_cap_gib:.1f}GiB", "cpu": "64GiB"},
            low_cpu_mem_usage=True)
    except (RuntimeError, ValueError) as e:
        log(f"[qlora] BLOCKER: GPU cannot serve {vram_cap_gib} GiB: {e}")
        raise
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lcfg = LoraConfig(r=int(q["r"]), lora_alpha=int(q["alpha"]),
                      lora_dropout=float(q["dropout"]),
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
                      task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    def encode(r):
        prompt_ids = tok(r["prompt"]).input_ids
        comp_text = json.dumps({"action": r["oracle"]}) + tok.eos_token
        comp_ids = tok(comp_text, add_special_tokens=False).input_ids
        ids = prompt_ids + comp_ids
        labs = [-100] * len(prompt_ids) + comp_ids
        return ids, labs

    enc_tr = [encode(r) for r in tr]
    enc_va = [encode(r) for r in va]

    def collate(batch, device):
        L = max(len(b[0]) for b in batch)
        pad_id = tok.pad_token_id
        x = torch.full((len(batch), L), pad_id, dtype=torch.long)
        at = torch.zeros((len(batch), L), dtype=torch.long)
        lb = torch.full((len(batch), L), -100, dtype=torch.long)
        for i, (ids, labs) in enumerate(batch):
            n = len(ids)
            x[i, :n] = torch.tensor(ids)
            at[i, :n] = 1
            lb[i, :n] = torch.tensor(labs)
        return x.to(device), at.to(device), lb.to(device)

    dev = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=float(q["lr"]))
    bs, ga = int(q["batch"]), int(q["grad_accum"])
    steps = max(math.ceil(len(enc_tr) / bs) // ga, 1) * int(q["epochs"])
    warm = max(int(0.05 * steps), 1)

    def sched(step):
        if step < warm:
            return step / warm
        p = (step - warm) / max(steps - warm, 1)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    best, curve = float("inf"), []
    global_step = 0
    try:
        for ep in range(int(q["epochs"])):
            g = torch.Generator().manual_seed(42 + ep)
            order = torch.randperm(len(enc_tr), generator=g).tolist()
            tot = 0.0
            for k in range(0, len(order), bs):
                batch = [enc_tr[i] for i in order[k:k + bs]]
                x, at, lb = collate(batch, dev)
                for p in opt.param_groups:
                    p["lr"] = float(q["lr"]) * sched(global_step)
                out = model(input_ids=x, attention_mask=at, labels=lb)
                loss = out.loss / ga
                loss.backward()
                tot += float(out.loss) * len(batch)
                if (k // bs + 1) % ga == 0 or k + bs >= len(order):
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    global_step += 1
            vll = _val_nll(model, enc_va, collate, dev)
            curve.append({"epoch": ep, "train_loss": tot / len(enc_tr),
                          "val_nll": vll})
            log(f"[qlora] ep{ep} train={tot / max(len(enc_tr), 1):.4f} "
                f"val_nll={vll:.4f}")
            if vll < best - 1e-4:
                best = vll
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                model.save_pretrained(out_dir)
                tok.save_pretrained(out_dir)
            else:
                log("[qlora] early stop (val NLL not improving)")
                break
    except torch.cuda.OutOfMemoryError as e:
        log(f"[qlora] BLOCKER: OOM mid-training: {e}")
        raise
    return {"curve": curve, "best_val_nll": best, "out": out_dir,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                          time.gmtime())}


def _val_nll(model, enc_va, collate, dev, bs=8):
    import torch
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for k in range(0, len(enc_va), bs):
            batch = enc_va[k:k + bs]
            x, at, lb = collate(batch, dev)
            out = model(input_ids=x, attention_mask=at, labels=lb)
            cnt = int((lb != -100).sum())
            tot += float(out.loss) * cnt
            n += cnt
    model.train()
    return tot / max(n, 1)
