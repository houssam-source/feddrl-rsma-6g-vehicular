#!/usr/bin/env bash
# Full-scale recursive HPO campaign + Qwen QLoRA fine-tune (server, RTX 4090).
# Usage: bash deploy/run_campaign_server.sh [ROUNDS] [QWEN_MODEL]
set -uo pipefail
cd "$(dirname "$0")/.."
ROUNDS="${1:-6}"
QWEN_MODEL="${2:-Qwen/Qwen3-14B}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p results/logs results/benchmarks

echo "[1/3] HPO campaign (${ROUNDS} DAgger rounds, full grid)"
python3 -m experiments.hpo_campaign --rounds "$ROUNDS" --configs-per-round 12 \
  --train-episodes 8 --val-episodes 5 || exit 1

echo "[2/3] installing fine-tune deps (user-local)"
python3 -m pip install --user -q transformers peft trl accelerate bitsandbytes datasets

echo "[3/3] QLoRA fine-tune of ${QWEN_MODEL} on results/benchmarks/manager_dataset.jsonl"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
python3 deploy/finetune_qwen.py --data results/benchmarks/manager_dataset.jsonl \
  --out results/benchmarks/qwen_manager_lora --model "$QWEN_MODEL" || exit 1

echo "campaign + fine-tune complete"
