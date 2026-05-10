#!/usr/bin/env bash
# Run post-training eval on a trained adapter, using the same 50 test samples
# and prompt template as baseline-e2b for a direct before/after comparison.
#
# Usage: bash scripts/eval_after_train.sh runs/e2b-lora-v1/adapter

set -euo pipefail

MODEL_DIR="${1:-}"
if [ -z "$MODEL_DIR" ]; then
    echo "usage: $0 <model_or_adapter_dir>"
    echo "  e.g. runs/e2b-fullft-v1/model   (full FT)"
    echo "       runs/e2b-lora-v1/adapter   (LoRA)"
    exit 1
fi

BASE="${BASE:-google/gemma-4-e2b-it}"   # only used for LoRA
RUN_NAME="$(basename "$(dirname "$MODEL_DIR")")"
OUT="data/eval/${RUN_NAME}"

python scripts/eval_adapter.py \
    --base "$BASE" \
    --adapter "$MODEL_DIR" \
    --test data/processed/test.jsonl \
    --out "$OUT" \
    --n 50 --max-new-tokens 1280

echo
echo "Eval written to $OUT"
echo "In a fresh chat, paste:  judge the batch at $OUT/judge_batch.jsonl"
