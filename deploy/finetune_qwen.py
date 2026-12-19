"""QLoRA fine-tune of a Qwen manager on oracle-labeled simulator traces (server GPU).

Reads results/benchmarks/manager_dataset.jsonl (produced by experiments/hpo_campaign.py)
and fine-tunes a Qwen model to emit the oracle controller choice as constrained JSON:

    {"controller": "greedy"|"beam"|"full"}

Runs on one RTX 4090 (24 GB) with 4-bit quantization + LoRA. Defaults to Qwen3-14B
(comfortable on 24 GB); set QWEN_MODEL to Qwen3-30B-A3B (MoE, ~19 GB, 120-196 tok/s on
4090) for maximum quality or Qwen3-VL-30B-A3B if vision inputs are added later.

Server usage:
    pip3 install --user transformers peft trl accelerate bitsandbytes
    python3 deploy/finetune_qwen.py --data results/benchmarks/manager_dataset.jsonl \
        --out results/benchmarks/qwen_manager_lora
"""

import argparse
import json
import random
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
    p.add_argument("--data", default="results/benchmarks/manager_dataset.jsonl")
    p.add_argument("--out", default="results/benchmarks/qwen_manager_lora")
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    args = p.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    random.seed(0)
    random.shuffle(rows)
    n_val = max(len(rows) // 5, 8)
    train_rows = rows[:-n_val]
    val_rows = rows[-n_val:]
    print(f"[qwen] dataset: {len(train_rows)} train / {len(val_rows)} val rows")

    def to_ds(rows):
        return Dataset.from_list([
            {"prompt": build_prompt(r) + "\n<answer>",
             "completion": json.dumps({"controller": r["oracle"]}) + "</answer>"}
            for r in rows
        ])

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_storage=torch.bfloat16,
                             llm_int8_enable_fp32_cpu_offload=False)
    import transformers.modeling_utils as _mu
    _mu.caching_allocator_warmup = lambda *a, **k: None  # skip 9 GiB pre-allocation (shared GPU)
    try:  # TRL <-> transformers 5.x: chunked-CE patch assumes bound methods
        import trl.trainer.sft_trainer as _st
        _orig_patch = _st._patch_chunked_ce_lm_head
        def _safe_patch(*a, **k):
            try:
                return _orig_patch(*a, **k)
            except (AttributeError, TypeError):
                return None
        _st._patch_chunked_ce_lm_head = _safe_patch
    except Exception:
        pass

    tok = AutoTokenizer.from_pretrained(args.model)
    # Load the 4-bit checkpoint; device_map places what fits in 5 GiB on the GPU and
    # overflows to CPU RAM. AWQ/GPTQ checkpoints self-quantize: no extra config.
    is_prequantized = any(t in args.model for t in ("-AWQ", "-GPTQ", "-GGUF"))
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=None if is_prequantized else bnb,
        device_map="auto", dtype="auto",
        max_memory={0: "5GiB", "cpu": "200GiB"},
        low_cpu_mem_usage=True, attn_implementation="eager",
    )
    model.config.use_cache = False
    peft_cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                          task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    sft_cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=args.lr,
        logging_steps=10,
        eval_strategy="epoch",
        bf16=True,
        max_length=384,
        gradient_checkpointing=True,
        report_to=[],
        save_strategy="epoch",
    )
    trainer = SFTTrainer(model=model, args=sft_cfg, train_dataset=to_ds(train_rows),
                         eval_dataset=to_ds(val_rows), peft_config=peft_cfg, processing_class=tok)
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"[qwen] saved LoRA adapter -> {args.out}")


if __name__ == "__main__":
    main()
