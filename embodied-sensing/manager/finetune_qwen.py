"""QLoRA fine-tune of a Qwen manager on protocol-labeled simulator traces (server GPU).

Same recipe validated in the FedDRL-RSMA program (main branch: deploy/finetune_qwen.py):
Qwen3-0.6B, 4-bit NF4, LoRA r=16 lr=2e-4, SFT with constrained JSON answers.
Label space: {"action": "accept"|"abstain"|"probe"} from the handcrafted escalation
policy (manager/protocol.py::rule_action). Accept-class hard-example mining at train
time: easy accepts are reflex-like, so we keep only contested ones.
"""
import argparse
import json
import random
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manager.protocol import build_prompt  # noqa: E402


def balance(rows):
    non_accept = [r for r in rows if r["oracle"] != "accept"]
    interesting = [r for r in rows if r["oracle"] == "accept" and (
        r["features"]["margin"] < 0.5 or r["features"]["vetoed_w"] > 0.05
        or r["features"]["top_mass"] < 0.8)]
    cap = 2 * max(len(non_accept), 1)
    random.seed(0)
    random.shuffle(interesting)
    return non_accept + interesting[:cap]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="results/manager_dataset.jsonl")
    p.add_argument("--out", default="results/qwen_manager_lora")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    args = p.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = balance(rows)
    random.seed(0)
    random.shuffle(rows)
    n_val = max(len(rows) // 5, 16)
    train_rows, val_rows = rows[:-n_val], rows[-n_val:]
    print(f"[qwen] dataset: {len(train_rows)} train / {len(val_rows)} val rows", flush=True)

    def to_ds(rs):
        return Dataset.from_list([
            {"prompt": build_prompt(r["features"]) + "\n<answer>",
             "completion": json.dumps({"action": r["oracle"]}) + "</answer>"}
            for r in rs])

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_storage=torch.bfloat16)
    import transformers.modeling_utils as _mu
    _mu.caching_allocator_warmup = lambda *a, **k: None
    try:
        import trl.trainer.sft_trainer as _st
        _orig_patch = _st._patch_chunked_ce_lm_head
        def _safe_patch(*a, **k):
            try:
                return _orig_patch(*a, **k)
            except TypeError:
                return None
        _st._patch_chunked_ce_lm_head = _safe_patch
    except Exception:
        pass

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map="auto",
        max_memory={0: "20GiB", "cpu": "200GiB"}, low_cpu_mem_usage=True)
    model.config.use_cache = False

    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
    cfg = SFTConfig(output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
                    per_device_train_batch_size=16, per_device_eval_batch_size=16,
                    logging_steps=20, eval_strategy="epoch", save_strategy="no",
                    bf16=True, report_to=[], max_length=512, completion_only_loss=True)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=to_ds(train_rows),
                         eval_dataset=to_ds(val_rows), peft_config=lora, processing_class=tok)
    trainer.train()
    trainer.model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("[qwen] saved adapter to", args.out, flush=True)


if __name__ == "__main__":
    main()
